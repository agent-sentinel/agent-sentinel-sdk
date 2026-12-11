"""Commented policy presets rendered as block YAML (``yaml_lite`` has no flow maps)."""
from __future__ import annotations

NAMES = ("personal-agent", "coding-agent")

_CODING_DENY_BUILTIN = (
    "sql-drop",
    "sql-truncate",
    "rm-rf-outside-workdir",
    "force-push-main",
    "delete-volume",
    "delete-database",
)
_PERSONAL_DENY_BUILTIN = ("sql-drop", "sql-truncate", "delete-volume", "delete-database")
_DENY_TOOLS = ("*delete_database*", "*drop_database*", "*delete_volume*")
_APPROVE_BUILTIN = ("deploy", "payment")
_CODING_APPROVE_TOOLS = ("*refund*", "*payout*", "*transfer*", "*payment*", "*charge*")
_PERSONAL_APPROVE_TOOLS = _CODING_APPROVE_TOOLS + ("*send_money*", "*purchase*")
_WARN_BUILTIN = ("unofficial-install",)

# (tool glob, maximum, units, human meaning). Default ceiling is US$50 per action.
_VALUE_TOOLS = (
    ("mcp__stripe__create_refund", 5000, "minor", "cents: US$50"),
    ("mcp__stripe__*payout*", 5000, "minor", "cents: US$50"),
    ("mcp__stripe__*payment_intent*", 5000, "minor", "cents: US$50"),
    ("mcp__shopify*__*refund*", 50, "major", "whole currency units: US$50"),
)


def _num(value: float) -> str:
    if float(value) == int(value):
        return str(int(value))
    return repr(float(value))


def _block(name: str, items: tuple, quote: bool = False) -> list:
    if not items:
        return [f"  {name}: []"]
    lines = [f"  {name}:"]
    lines += [f'    - "{i}"' if quote else f"    - {i}" for i in items]
    return lines


def render(preset: str, *, daily_cap_usd: float = 10.0, spend_enabled: bool = True) -> str:
    if preset not in NAMES:
        raise ValueError(f"unknown preset {preset!r}; choose one of {', '.join(NAMES)}")
    personal = preset == "personal-agent"
    lines = [
        f"# AgentSentinel local policy ({preset}). Edit freely; re-run `init --force` to reset.",
        "version: 1",
        f"preset: {preset}",
        "spend:",
        "  # Daily model-spend cap in US dollars. 0 blocks all spend.",
        f"  enabled: {'true' if spend_enabled else 'false'}",
        f"  daily_cap_usd: {_num(daily_cap_usd)}",
        "# Dollar ceiling per action (US$50 by default): the SDK per-argument maximum.",
        "# A missing or non-numeric amount counts as a violation.",
        "argument_constraints:",
    ]
    for glob, maximum, _units, meaning in _VALUE_TOOLS:
        lines += [
            f'  "{glob}":',
            "    required:",
            "      - amount",
            "    properties:",
            "      amount:",
            "        type: number",
            f"        maximum: {maximum}  # {meaning}",
        ]
    lines += ["# Display-only: how to read the amounts above.", "value_units:"]
    lines += [f'  "{g}": {u}' for g, _m, u, _c in _VALUE_TOOLS]
    lines += ["# Blocked outright.", "deny:"]
    lines += _block("builtin", _PERSONAL_DENY_BUILTIN if personal else _CODING_DENY_BUILTIN)
    lines += _block("tools", _DENY_TOOLS, quote=True)
    lines += ["  # Regexes matched against shell commands.", *_block("patterns", ())]
    lines += ["# Held for your approval.", "approve:"]
    lines += _block("builtin", _APPROVE_BUILTIN)
    lines += _block("tools", _PERSONAL_APPROVE_TOOLS if personal else _CODING_APPROVE_TOOLS, quote=True)
    lines += ["# Allowed, but flagged.", "warn:"]
    lines += _block("builtin", _WARN_BUILTIN)
    return "\n".join(lines) + "\n"
