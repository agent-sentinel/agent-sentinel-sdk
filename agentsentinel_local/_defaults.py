"""Connection defaults shared by ``agentsentinel_local`` and the SDK.

``DEFAULT_PLATFORM_URL`` is the only place in either package that spells the
hosted platform host.
"""
from __future__ import annotations

DEFAULT_PLATFORM_URL = "https://api.agentsentinel.dev"

PLATFORM_URL_ENV_VARS = ("AGENT_SENTINEL_PLATFORM_URL", "AGENT_SENTINEL_URL")
