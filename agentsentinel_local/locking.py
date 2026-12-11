"""Cross-process exclusive file lock (``fcntl.flock`` on POSIX, ``msvcrt.locking`` on Windows)."""
from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .paths import ensure_private_dir

try:  # POSIX
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]
try:  # Windows
    import msvcrt
except ImportError:
    msvcrt = None  # type: ignore[assignment]

ACQUIRE_TIMEOUT_S = 1.0
_POLL_S = 0.005


class LockTimeout(OSError):  # noqa: N818
    """The lock could not be acquired within the timeout."""


def lock_path(path: Path) -> Path:
    path = Path(path)
    return path.with_suffix(path.suffix + ".lock")


def _try_lock(fd: int) -> bool:
    if fcntl is not None:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError):
            return False
        return True
    if msvcrt is not None:  # pragma: no cover - Windows
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    raise OSError("no file locking available on this platform")  # pragma: no cover


def _unlock(fd: int) -> None:
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_UN)
    elif msvcrt is not None:  # pragma: no cover - Windows
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


@contextmanager
def locked(path: Path, timeout: float = ACQUIRE_TIMEOUT_S) -> Iterator[None]:
    """Hold an exclusive lock on ``<path>.lock`` (created beside ``path``) for the block.

    The lock file is never deleted: removing it would let two processes lock
    different inodes. The kernel drops the lock if the holder dies.
    """
    lp = lock_path(path)
    ensure_private_dir(lp.parent)
    fd = os.open(str(lp), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        deadline = time.monotonic() + timeout
        while not _try_lock(fd):
            if time.monotonic() >= deadline:
                raise LockTimeout(f"timed out waiting for lock {lp}")
            time.sleep(_POLL_S)
        try:
            yield
        finally:
            try:
                _unlock(fd)
            except OSError:
                pass
    finally:
        os.close(fd)
