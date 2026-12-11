"""Machine state (``local.json``) and atomic file writes."""
from __future__ import annotations

import json
import os
import sys
import uuid
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from . import paths

_POSIX = os.name == "posix"


def atomic_write(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via a same-dir temp file and ``os.replace`` (0o600 on POSIX)."""
    import tempfile  # lazy: tempfile pulls in logging/shutil, too slow for the hook path

    path = Path(path)
    paths.ensure_private_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        if _POSIX:
            os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


@dataclass
class LocalState:
    install_id: str = ""
    marketplace: str | None = None
    harness: str | None = None
    telemetry: str = "unasked"  # "unasked" | "on" | "off"
    pinged: list = field(default_factory=list)
    last_denial_nudge: str | None = None
    last_shared_budget_nudge: str | None = None
    signed_in: bool = False
    org_name: str | None = None


def save_state(state: LocalState) -> None:
    atomic_write(paths.local_state_path(), json.dumps(asdict(state), indent=2, sort_keys=True) + "\n")


def load_state() -> LocalState:
    """Read ``local.json``; a missing or unreadable file yields fresh state with a new install id."""
    state = LocalState()
    try:
        raw = json.loads(paths.local_state_path().read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            names = {f.name for f in fields(LocalState)}
            for key, value in raw.items():
                if key in names:
                    setattr(state, key, value)
    except (OSError, ValueError):
        pass
    if state.telemetry not in ("unasked", "on", "off"):
        state.telemetry = "unasked"
    if not isinstance(state.pinged, list):
        state.pinged = []
    if not isinstance(state.install_id, str) or not state.install_id:
        state.install_id = str(uuid.uuid4())
        try:
            save_state(state)
        except OSError:
            print("agentsentinel: could not persist install id", file=sys.stderr)
    return state
