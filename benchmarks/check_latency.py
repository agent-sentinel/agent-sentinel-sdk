"""Latency of the ``agentsentinel-runtime check`` hook command, on two paths.

(a) shipped path (the published claim): ``python -S -c "<import entry; main(check)>"``
    with the SDK dir on ``sys.path``, which is what the plugins' bundled runner does.
(b) the installed console script (informational).

Each case is spawned N times in a throwaway config/state dir; p50/p95/p99 wall time
in ms are printed per case and path, with a bare ``python -S -c pass`` baseline and
the load average. Unset PYTHONDONTWRITEBYTECODE so bytecode is cached.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SDK_DIR = str(Path(__file__).resolve().parent.parent)

CASES = {
    "deny": {"tool": "Bash", "args": {"command": "psql -c 'DROP TABLE users'"}},
    "allow": {"tool": "Bash", "args": {"command": "ls"}},
    "approve": {"tool": "Bash", "args": {"command": "terraform apply"}},
}

SHIPPED_CODE = (
    f"import sys; sys.path.insert(0, {SDK_DIR!r}); "
    "from agentsentinel_local.entry import main; "
    "sys.exit(main(['check','--harness','generic']))"
)


def _script() -> str:
    name = "agentsentinel-runtime.exe" if os.name == "nt" else "agentsentinel-runtime"
    return str(Path(sys.executable).parent / name)


def _pct(sorted_ms: list, q: float) -> float:
    return sorted_ms[min(len(sorted_ms) - 1, round(q * (len(sorted_ms) - 1)))]


def _measure(cmd: list, data: str, env: dict, runs: int, warmup: int) -> tuple:
    samples = []
    for i in range(warmup + runs):
        t0 = time.perf_counter()
        subprocess.run(cmd, input=data, text=True, capture_output=True, env=env, check=False)
        dt = (time.perf_counter() - t0) * 1000
        if i >= warmup:
            samples.append(dt)
    samples.sort()
    return tuple(_pct(samples, q) for q in (0.5, 0.95, 0.99))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()
    if os.environ.get("PYTHONDONTWRITEBYTECODE"):
        print("warning: PYTHONDONTWRITEBYTECODE is set; unset it for a meaningful number", file=sys.stderr)
    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else float("nan")
    print(
        f"python {platform.python_version()} on {platform.platform()}; "
        f"{os.cpu_count()} cores; load {load:.1f}; {args.runs} runs/case, {args.warmup} warmup"
    )
    exit_code = 0
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, AGENTSENTINEL_CONFIG_DIR=f"{tmp}/cfg", AGENTSENTINEL_STATE_DIR=f"{tmp}/state")
        p50, p95, p99 = _measure([sys.executable, "-S", "-c", "pass"], "", env, args.runs, args.warmup)
        print(f"{'baseline':<24}{'p50':>8}{'p95':>8}{'p99':>8}  (ms)  python -S -c pass")
        print(f"{'':<24}{p50:>8.1f}{p95:>8.1f}{p99:>8.1f}")
        paths = (
            ("shipped (python -S)", [sys.executable, "-S", "-c", SHIPPED_CODE]),
            ("console script (info)", [_script(), "check", "--harness", "generic"]),
        )
        for label, cmd in paths:
            print(f"{label:<24}{'p50':>8}{'p95':>8}{'p99':>8}  (ms)")
            for name, payload in CASES.items():
                data = json.dumps({"harness": "generic", **payload})
                p50, p95, p99 = _measure(cmd, data, env, args.runs, args.warmup)
                print(f"  {name:<22}{p50:>8.1f}{p95:>8.1f}{p99:>8.1f}")
                if label.startswith("shipped") and name != "approve" and p95 >= 50:
                    exit_code = 1
    print("PASS" if exit_code == 0 else "FAIL", "(shipped deny/allow p95 target < 50 ms; approve is informational)")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
