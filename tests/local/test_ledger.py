from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys

import pytest

from agentsentinel_local import ledger

SDK_KEYS_FALLBACK = {"id", "timestamp", "action", "cost_usd", "duration_ms", "outcome", "tags", "payload"}


@pytest.fixture(autouse=True)
def state(monkeypatch, tmp_path):
    d = tmp_path / "state"
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(d))
    return d


def _entry(i: int = 0) -> dict:
    return {
        "action": "Bash",
        "inputs": {"tool": "Bash", "args_digest": ledger.args_digest({"command": "ls", "n": i})},
        "outcome": "allowed",
        "harness": "claude-code",
        "session_id": "s1",
        "decision": "allow",
        "reason_code": "ok",
    }


def test_ledger_line_shape_matches_sdk(monkeypatch, tmp_path) -> None:
    from agent_sentinel.ledger import Ledger

    home = tmp_path / "sdk"
    monkeypatch.setenv("AGENT_SENTINEL_HOME", str(home))
    Ledger.reset()
    Ledger.record("a", {"x": 1}, None, 0.0, 1.0, "success", [])
    Ledger.reset()
    sdk_keys = set(json.loads((home / "ledger.jsonl").read_text().splitlines()[0]))
    assert sdk_keys  # sanity

    ledger.append(_entry())
    line = json.loads(ledger.ledger_path().read_text().splitlines()[0])
    assert sdk_keys <= set(line)
    assert {"inputs", "outputs", "harness", "session_id", "decision", "reason_code"} <= set(line)
    assert len(line["id"]) == 32
    assert line["timestamp"].endswith("Z")
    assert line["cost_usd"] == 0.0 and line["duration_ms"] == 0.0 and line["tags"] == []
    assert line["outputs"] is None


def test_ledger_never_stores_raw_args() -> None:
    secret = "SUPER-SECRET-TOKEN-123"
    for bad in (
        {"tool": "Bash", "command": secret},
        {"tool": "Bash", "args_digest": "x", "args": {"command": secret}},
        secret,
        None,
        {},
        {"tool": "Bash"},
        {"args_digest": "a" * 64},
        {"tool": "Bash", "args_digest": "SECRET-not-hex"},
        {"tool": "Bash", "args_digest": "A" * 64},
        {"tool": "Bash", "args_digest": "a" * 63},
        {"tool": ["Bash"], "args_digest": "a" * 64},
    ):
        entry = _entry()
        entry["inputs"] = bad
        with pytest.raises(ValueError):
            ledger.append(entry)
    assert not ledger.ledger_path().exists()
    ok = _entry()
    ok["payload"] = {"inputs": {"command": secret}}  # caller payload is ignored
    ledger.append(ok)
    text = ledger.ledger_path().read_text()
    assert secret not in text
    assert json.loads(text)["payload"]["inputs"] == ok["inputs"]


@pytest.mark.skipif(os.name != "posix", reason="posix modes")
def test_ledger_first_dirs_private(tmp_path, monkeypatch) -> None:
    fresh = tmp_path / "a" / "b" / "state"
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(fresh))
    ledger.append(_entry())
    assert fresh.stat().st_mode & 0o777 == 0o700


def test_args_digest_is_canonical() -> None:
    assert ledger.args_digest({"a": 1, "b": 2}) == ledger.args_digest({"b": 2, "a": 1})


def test_iter_entries_skips_corrupt_and_filters_since() -> None:
    from datetime import datetime, timezone

    ledger.append({**_entry(1), "timestamp": "2020-01-01T00:00:00.000000Z"})
    with open(ledger.ledger_path(), "a") as fh:
        fh.write("not json\n{\"half\": \n\n[1,2]\n")
    ledger.append(_entry(2))
    assert len(list(ledger.iter_entries())) == 2
    since = datetime(2021, 1, 1, tzinfo=timezone.utc)  # noqa: UP017
    got = list(ledger.iter_entries(since))
    assert len(got) == 1 and got[0]["inputs"]["args_digest"] == _entry(2)["inputs"]["args_digest"]


def test_iter_entries_missing_file() -> None:
    assert list(ledger.iter_entries()) == []


@pytest.mark.skipif(os.name != "posix", reason="posix modes")
def test_ledger_modes() -> None:
    ledger.append(_entry())
    assert (ledger.ledger_path().stat().st_mode & 0o777) == 0o600
    assert (ledger.ledger_path().parent.stat().st_mode & 0o777) == 0o700


def _worker(n: int) -> None:
    from agentsentinel_local import ledger as lg

    for _ in range(n):
        lg.append({"action": "Bash", "inputs": {"tool": "Bash", "args_digest": "a" * 64}, "pad": "y" * 5000})


def test_ledger_concurrent_lines_intact(state, monkeypatch) -> None:
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(state))
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_worker, args=(50,)) for _ in range(8)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    lines = ledger.ledger_path().read_text().splitlines()
    assert len(lines) == 400
    assert all(json.loads(line)["action"] == "Bash" for line in lines)
    assert len({json.loads(line)["id"] for line in lines}) == 400


@pytest.mark.skipif(os.name != "posix" or (hasattr(os, "geteuid") and os.geteuid() == 0), reason="needs non-root posix")
def test_readonly_state_dir_raises_cleanly(state) -> None:
    state.mkdir(mode=0o700)
    state.chmod(0o500)
    try:
        with pytest.raises(OSError):
            ledger.append(_entry())
    finally:
        state.chmod(0o700)


def test_lock_timeout_is_oserror(state) -> None:
    from agentsentinel_local import locking

    assert issubclass(locking.LockTimeout, OSError)
    target = state / "x.json"
    with locking.locked(target):
        t = mp.get_context("spawn").Process(target=_try_lock_other, args=(str(state),))
        t.start()
        t.join(30)
        assert t.exitcode == 0
    assert (state / "x.json.lock").exists()


def _try_lock_other(state_dir: str) -> None:
    from pathlib import Path

    from agentsentinel_local import locking

    try:
        with locking.locked(Path(state_dir) / "x.json", timeout=0.2):
            sys.exit(1)
    except locking.LockTimeout:
        sys.exit(0)
