"""Stdlib-only local runtime core for AgentSentinel plugins.

Must stay importable in milliseconds under a bare ``python3 -S``: standard
library only, Python 3.9 syntax, never import ``agent_sentinel``.
"""
from __future__ import annotations

__version__ = "0.1.2"
