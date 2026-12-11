"""Load and validate the local policy file."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import presets, yaml_lite
from .detectors import BUILTIN_IDS

_TOP_KEYS = frozenset(
    {"version", "preset", "spend", "argument_constraints", "value_units", "deny", "approve", "warn"}
)
_SECTION_KEYS = {
    "spend": frozenset({"enabled", "daily_cap_usd"}),
    "deny": frozenset({"builtin", "tools", "patterns"}),
    "approve": frozenset({"builtin", "tools"}),
    "warn": frozenset({"builtin"}),
}
_UNITS = ("minor", "major")
_SDK_TYPES = ("string", "number", "integer", "boolean", "array", "object")


class PolicyError(ValueError):
    """The policy file is unreadable or invalid; the message names the key or line."""


@dataclass(frozen=True)
class LocalPolicy:
    version: int = 1
    preset: str = "coding-agent"
    spend_enabled: bool = True
    daily_cap_usd: float = 10.0
    argument_constraints: dict = field(default_factory=dict)
    value_units: dict = field(default_factory=dict)
    deny_builtin: tuple = ()
    deny_tools: tuple = ()
    deny_patterns: tuple = ()
    approve_builtin: tuple = ()
    approve_tools: tuple = ()
    warn_builtin: tuple = ()


def _mapping(value: Any, key: str) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise PolicyError(f"{key}: must be a mapping")
    return value


def _strings(value: Any, key: str) -> tuple:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise PolicyError(f"{key}: must be a list of strings")
    return tuple(value)


def _builtins(value: Any, key: str) -> tuple:
    ids = _strings(value, key)
    for i in ids:
        if i not in BUILTIN_IDS:
            raise PolicyError(f"{key}: unknown builtin id {i!r}; known: {', '.join(sorted(BUILTIN_IDS))}")
    return ids


def _section(data: dict, name: str) -> dict:
    sec = _mapping(data.get(name), name)
    unknown = sorted(str(k) for k in set(sec) - _SECTION_KEYS[name])
    if unknown:
        raise PolicyError(f"{name}: unknown key {unknown[0]!r}")
    return sec


def _fill_from_preset(data: dict, preset: str) -> dict:
    """Absent or null sections and sub-keys come from the named preset; only ``[]``/``{}`` mean none.

    Failing open (an omitted ``deny`` meaning no denies) would silently disable protection.
    """
    base = yaml_lite.loads(presets.render(preset))
    out = dict(data)
    for key in ("spend", "deny", "approve", "warn", "argument_constraints", "value_units"):
        if out.get(key) is None:
            out[key] = base[key]
    for key, subkeys in _SECTION_KEYS.items():
        section = out[key]
        if not isinstance(section, dict):
            continue  # reported by _section
        filled = dict(section)
        for sub in subkeys:
            if filled.get(sub) is None:
                filled[sub] = base[key][sub]
        out[key] = filled
    return out


def _check_spec(glob: str, spec: dict) -> None:
    required = spec.get("required")
    if required is not None and (
        not isinstance(required, list) or not all(isinstance(r, str) for r in required)
    ):
        raise PolicyError(f"argument_constraints.{glob}.required: must be a list of strings")
    props = spec.get("properties")
    if props is None:
        return
    if not isinstance(props, dict):
        raise PolicyError(f"argument_constraints.{glob}.properties: must be a mapping")
    for name, field_spec in props.items():
        where = f"argument_constraints.{glob}.properties.{name}"
        if not isinstance(field_spec, dict):
            raise PolicyError(f"{where}: must be a mapping")
        ftype = field_spec.get("type")
        if ftype is not None and ftype not in _SDK_TYPES:
            raise PolicyError(f"{where}.type: must be one of {', '.join(_SDK_TYPES)} (got {ftype!r})")
        for bound in ("minimum", "maximum"):
            value = field_spec.get(bound)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            ):
                raise PolicyError(f"{where}.{bound}: must be a finite number (got {value!r})")


def _from_data(data: Any) -> LocalPolicy:
    if not isinstance(data, dict):
        raise PolicyError("policy must be a mapping of settings")
    unknown = sorted(str(k) for k in set(data) - _TOP_KEYS)
    if unknown:
        raise PolicyError(f"unknown top-level key {unknown[0]!r}")
    version = data.get("version", 1)
    if isinstance(version, bool) or version != 1:
        raise PolicyError("version: must be 1")
    preset = data.get("preset", "coding-agent")
    if preset is None:
        preset = "coding-agent"
    if not isinstance(preset, str) or preset not in presets.NAMES:
        raise PolicyError(f"preset: unknown preset {preset!r}; choose one of {', '.join(presets.NAMES)}")
    data = _fill_from_preset(data, preset)

    spend = _section(data, "spend")
    enabled = spend.get("enabled", True)
    if not isinstance(enabled, bool):
        raise PolicyError(f"spend.enabled: must be a real boolean, use true or false (got {enabled!r})")
    cap = spend.get("daily_cap_usd", 10)
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap) or cap < 0:
        raise PolicyError(f"spend.daily_cap_usd: must be a non-negative number (got {cap!r})")

    constraints = _mapping(data.get("argument_constraints"), "argument_constraints")
    for glob, spec in constraints.items():
        if not isinstance(spec, dict):
            raise PolicyError(f"argument_constraints.{glob}: must be a mapping")
        _check_spec(glob, spec)
    units = _mapping(data.get("value_units"), "value_units")
    for glob, unit in units.items():
        if unit not in _UNITS:
            raise PolicyError(f"value_units.{glob}: must be 'minor' or 'major' (got {unit!r})")

    deny, approve, warn = _section(data, "deny"), _section(data, "approve"), _section(data, "warn")
    patterns = _strings(deny.get("patterns"), "deny.patterns")
    for idx, pattern in enumerate(patterns):
        try:
            re.compile(pattern)
        except re.error as exc:
            raise PolicyError(f"deny.patterns[{idx}]: invalid regex {pattern!r}: {exc}") from exc

    return LocalPolicy(
        version=1,
        preset=preset,
        spend_enabled=enabled,
        daily_cap_usd=float(cap),
        argument_constraints={str(k): v for k, v in constraints.items()},
        value_units={str(k): v for k, v in units.items()},
        deny_builtin=_builtins(deny.get("builtin"), "deny.builtin"),
        deny_tools=_strings(deny.get("tools"), "deny.tools"),
        deny_patterns=patterns,
        approve_builtin=_builtins(approve.get("builtin"), "approve.builtin"),
        approve_tools=_strings(approve.get("tools"), "approve.tools"),
        warn_builtin=_builtins(warn.get("builtin"), "warn.builtin"),
    )


def parse_policy(text: str) -> LocalPolicy:
    try:
        data = yaml_lite.loads(text)
    except yaml_lite.YamlLiteError as exc:
        raise PolicyError(str(exc)) from exc
    return _from_data(data)


def load_policy(path: Path) -> LocalPolicy:
    """Load ``path``; a missing file means the ``coding-agent`` preset defaults."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return parse_policy(presets.render("coding-agent"))
    except (OSError, UnicodeDecodeError) as exc:
        raise PolicyError(f"{path}: cannot read policy: {exc}") from exc
    try:
        return parse_policy(text)
    except PolicyError as exc:
        raise PolicyError(f"{path}: {exc}") from exc
