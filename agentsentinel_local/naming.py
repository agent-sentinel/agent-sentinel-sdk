"""The command a person types to reach this CLI, for every hint and usage line.

Precedence (R60/R61): a harness that offers its own command (``hermes agentsentinel``,
``openclaw agentsentinel``, set with ``use``) > the plugin bundle's own launcher > the PyPI
name ``agentsentinel-runtime``.

The launcher is found from where this package lives, never from the environment: when it is
``<bundle>/vendor/agentsentinel_local/`` and ``<bundle>/libexec/agentsentinel`` is a regular
file, hints name that file, single-quoted for POSIX shells. The Claude Code, Codex, Cursor and
Grok Build plugins put nothing on PATH, so that path is what the user can actually run.

A name holding a control or format character (Cc/Cf: ESC, C1, bidi overrides, ...) is never
displayed; the standalone name is used instead.
"""
from __future__ import annotations

import functools
import os
import stat
import unicodedata

STANDALONE = "agentsentinel-runtime"
_program: list = [None]  # a harness's own command, or None


def _displayable(name: str) -> bool:
    return bool(name) and not any(unicodedata.category(ch) in ("Cc", "Cf") for ch in name)


def _quote(path: str) -> str:
    return "'" + path.replace("'", "'\\''") + "'"


@functools.lru_cache(maxsize=1)
def bundle_launcher() -> str | None:
    """The quoted path of this bundle's ``libexec/agentsentinel``, or None (an SDK install)."""
    try:
        package = os.path.dirname(os.path.abspath(__file__))
        vendor = os.path.dirname(package)
        if os.path.basename(package) != "agentsentinel_local" or os.path.basename(vendor) != "vendor":
            return None
        launcher = os.path.join(os.path.dirname(vendor), "libexec", "agentsentinel")
        if not stat.S_ISREG(os.lstat(launcher).st_mode):
            return None
    except (OSError, ValueError):
        return None
    return _quote(launcher) if _displayable(launcher) else None


def program() -> str:
    pinned = _program[0]
    if pinned is not None:
        return pinned if _displayable(pinned) else STANDALONE
    return bundle_launcher() or STANDALONE


def command(args: str) -> str:
    """``<program> <args>``, e.g. ``command("login")``."""
    return f"{program()} {args}"


def doctor_command(harness: str | None = None) -> str:
    """The command that runs the local doctor, for hints.

    A harness's own command (``openclaw agentsentinel doctor``) runs it as is; the bundle
    launcher and the PyPI CLI need ``doctor --local`` (plain ``doctor`` is not a bundle command,
    and in an SDK install it is the platform doctor), plus ``--harness`` when it is known.
    """
    pinned = _program[0]
    if pinned is not None and _displayable(pinned):
        return command("doctor")
    args = "doctor --local"
    if harness and _displayable(harness) and all(c.isalnum() or c in "-_" for c in harness):
        args += f" --harness {harness}"
    return command(args)


def use(name: str | None) -> str | None:
    """Pin a harness's own command (None unpins); returns the previous pin."""
    previous = _program[0]
    _program[0] = name
    return previous
