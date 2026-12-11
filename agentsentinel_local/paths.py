"""Where the local runtime keeps its policy, machine state and ledger.

Policy and ``local.json`` live in the config dir, the ledger and spend files in
the state dir. On Windows both are ``%APPDATA%\\agentsentinel``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from ._defaults import DEFAULT_PLATFORM_URL, PLATFORM_URL_ENV_VARS

_APP = "agentsentinel"


def _windows_dir() -> Path:
    appdata = os.environ.get("APPDATA")
    base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
    return base / _APP


def config_dir() -> Path:
    override = os.environ.get("AGENTSENTINEL_CONFIG_DIR")
    if override:
        return Path(override)
    if sys.platform == "win32":
        return _windows_dir()
    return Path.home() / ".config" / _APP


def state_dir() -> Path:
    override = os.environ.get("AGENTSENTINEL_STATE_DIR")
    if override:
        return Path(override)
    if sys.platform == "win32":
        return _windows_dir()
    return Path.home() / ".local" / "state" / _APP


def policy_path() -> Path:
    return config_dir() / "policy.yaml"


def local_state_path() -> Path:
    return config_dir() / "local.json"


def platform_url(explicit: str | None = None) -> str:
    """Platform base URL: explicit > AGENT_SENTINEL_PLATFORM_URL > AGENT_SENTINEL_URL > default."""
    candidates = [explicit] + [os.environ.get(v) for v in PLATFORM_URL_ENV_VARS]
    for value in candidates:
        url = (value or "").strip().rstrip("/")
        if url:
            return url
    return DEFAULT_PLATFORM_URL


def console_url() -> str:
    """Console base URL: AGENTSENTINEL_CONSOLE_URL (trailing slash trimmed) or the hosted default."""
    value = (os.environ.get("AGENTSENTINEL_CONSOLE_URL") or "").strip().rstrip("/")
    return value or "https://console.agentsentinel.dev"


def ensure_private_dir(path: Path) -> None:
    """Create ``path`` and any missing ancestors; dirs inside state/config roots get 0o700."""
    path = Path(path)
    roots = [state_dir(), config_dir()]
    missing = []
    cur = path
    while not cur.exists() and cur != cur.parent:
        missing.append(cur)
        cur = cur.parent
    for d in reversed(missing):
        private = any(d == r or r in d.parents for r in roots)
        try:
            os.mkdir(str(d), 0o700 if private else 0o777)
        except FileExistsError:
            pass
