from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
from datetime import datetime

import pytest

from agentsentinel_local import paths, pricing, spend

NOW = datetime(2026, 12, 10, 12, 0, 0)  # naive: local time


@pytest.fixture(autouse=True)
def state(monkeypatch, tmp_path):
    d = tmp_path / "state"
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(d))
    return d


def _worker(n: int) -> None:
    from agentsentinel_local import spend as sp

    for _ in range(n):
        sp.record("claude-sonnet-4", 1, 1, 0.01, NOW, harness="h")


def test_spend_concurrent_no_lost_update(state) -> None:
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_worker, args=(50,)) for _ in range(8)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    assert round(spend.today(NOW), 2) == 4.00
    data = json.loads((state / "spend" / "2026-12-10.json").read_text())
    assert data["events"] == 400
    assert round(data["by_harness"]["h"], 2) == 4.00


def test_spend_rolls_over_at_local_midnight() -> None:
    a = datetime(2026, 12, 10, 23, 59, 59)
    b = datetime(2026, 12, 11, 0, 0, 1)
    spend.record(None, 0, 0, 1.5, a, harness="h")
    assert spend.today(a) == 1.5
    assert spend.today(b) == 0.0
    assert spend.record(None, 0, 0, 0.5, b, harness="h") == 0.5
    assert spend.today(a) == 1.5


def test_aware_now_uses_local_date(monkeypatch) -> None:
    from datetime import timezone

    aware = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)  # noqa: UP017
    spend.record(None, 0, 0, 1.0, aware, harness="h")
    assert spend.today(aware) == 1.0
    day = aware.astimezone().strftime("%Y-%m-%d")
    assert (paths.state_dir() / "spend" / f"{day}.json").exists()


def test_unknown_model_priced_high_and_tagged(state) -> None:
    known_cost, known = pricing.calculate_token_cost("gpt-4", 1_000_000, 1_000_000)
    assert known
    total = spend.record("totally-unknown-model", 1_000_000, 1_000_000, None, NOW, harness="h")
    top = max(
        p.input_price_per_1m + p.output_price_per_1m
        for t in pricing.ALL_PRICING.values()
        for p in t.values()
    )
    assert total == pytest.approx(top)
    assert total >= known_cost
    data = json.loads((state / "spend" / "2026-12-10.json").read_text())
    assert data["estimated_usd"] == pytest.approx(top)


def test_none_model_is_estimated_and_known_model_is_not(state) -> None:
    spend.record(None, 1000, 1000, None, NOW, harness="h")
    data = json.loads((state / "spend" / "2026-12-10.json").read_text())
    assert data["estimated_usd"] > 0
    est = data["estimated_usd"]
    spend.record("gpt-4", 1000, 1000, None, NOW, harness="h")
    data = json.loads((state / "spend" / "2026-12-10.json").read_text())
    assert data["estimated_usd"] == est
    assert data["total_usd"] > est


def test_explicit_cost_not_estimated(state) -> None:
    spend.record("unknown", 5, 5, 0.25, NOW, harness="h")
    data = json.loads((state / "spend" / "2026-12-10.json").read_text())
    assert data["estimated_usd"] == 0.0 and data["total_usd"] == 0.25


def test_harnesses_today() -> None:
    assert spend.harnesses_today(NOW) == set()
    spend.record(None, 0, 0, 0.1, NOW, harness="claude-code")
    spend.record(None, 0, 0, 0.0, NOW, harness="codex")
    assert spend.harnesses_today(NOW) == {"claude-code"}


@pytest.mark.parametrize(
    "args",
    [
        (None, -1, 0, 0.1),
        (None, 0, -1, 0.1),
        (None, 0, 0, -0.1),
        (None, 0, 0, math.nan),
        (None, 0, 0, math.inf),
        (None, math.inf, 0, None),
        (None, 0, math.nan, None),
    ],
)
def test_invalid_inputs_rejected(args) -> None:
    with pytest.raises(ValueError):
        spend.record(*args[:4], NOW, harness="h")
    assert spend.today(NOW) == 0.0


@pytest.mark.parametrize(
    "content",
    [
        "{nope",
        "{}",
        "[]",
        '{"total_usd": NaN, "by_harness": {}, "estimated_usd": 0.0, "events": 0}',
        '{"total_usd": "x", "by_harness": {}, "estimated_usd": 0.0, "events": 0}',
        '{"total_usd": 1.0, "by_harness": {}, "estimated_usd": 0.0}',
        '{"total_usd": -1.0, "by_harness": {}, "estimated_usd": 0.0, "events": 0}',
        '{"total_usd": 1.0, "by_harness": {"h": NaN}, "estimated_usd": 0.0, "events": 0}',
        '{"total_usd": 1.0, "by_harness": {}, "estimated_usd": 0.0, "events": -2}',
    ],
)
def test_corrupt_day_file_raises_and_is_preserved(state, content) -> None:
    (state / "spend").mkdir(parents=True)
    f = state / "spend" / "2026-12-10.json"
    f.write_text(content)
    with pytest.raises(spend.SpendStateError):
        spend.today(NOW)
    with pytest.raises(spend.SpendStateError):
        spend.harnesses_today(NOW)
    assert issubclass(spend.SpendStateError, ValueError)
    assert f.read_text() == content  # readers never touch it
    with pytest.raises(spend.SpendStateError) as ei:
        spend.record(None, 0, 0, 0.2, NOW, harness="h")
    assert ei.value.path == f
    assert str(f) in str(ei.value) and "delete it to reset" in str(ei.value)
    # untouched: same content, nothing moved aside, still raising
    assert f.read_text() == content
    assert [p.name for p in (state / "spend").iterdir() if "corrupt" in p.name] == []
    with pytest.raises(spend.SpendStateError):
        spend.today(NOW)
    f.unlink()
    assert spend.record(None, 0, 0, 0.2, NOW, harness="h") == 0.2


@pytest.mark.skipif(os.name != "posix", reason="posix modes")
def test_fresh_state_dir_private_spend_first(tmp_path, monkeypatch) -> None:
    fresh = tmp_path / "x" / "state"
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(fresh))
    spend.record(None, 0, 0, 0.1, NOW, harness="h")
    assert fresh.stat().st_mode & 0o777 == 0o700
    assert (fresh / "spend").stat().st_mode & 0o777 == 0o700


@pytest.mark.skipif(os.name != "posix", reason="posix modes")
def test_fresh_config_dir_private_via_atomic_write(tmp_path, monkeypatch) -> None:
    from agentsentinel_local.state import atomic_write

    fresh = tmp_path / "y" / "cfg"
    monkeypatch.setenv("AGENTSENTINEL_CONFIG_DIR", str(fresh))
    atomic_write(paths.local_state_path(), "{}")
    assert fresh.stat().st_mode & 0o777 == 0o700


@pytest.mark.skipif(os.name != "posix", reason="posix modes")
def test_modes(state) -> None:
    spend.record(None, 0, 0, 0.1, NOW, harness="h")
    assert (state / "spend").stat().st_mode & 0o777 == 0o700
    assert (state / "spend" / "2026-12-10.json").stat().st_mode & 0o777 == 0o600


@pytest.mark.skipif(os.name != "posix" or (hasattr(os, "geteuid") and os.geteuid() == 0), reason="needs non-root posix")
def test_readonly_state_dir_raises_cleanly(state) -> None:
    state.mkdir(mode=0o700)
    state.chmod(0o500)
    try:
        with pytest.raises(OSError):
            spend.record(None, 0, 0, 0.1, NOW, harness="h")
    finally:
        state.chmod(0o700)
