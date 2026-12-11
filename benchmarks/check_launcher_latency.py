"""Latency of the plugin launcher: ``bin/agentsentinel check --harness generic`` (deny and allow).

Spawns the real launcher N times per case in a throwaway config/state dir and prints
p50/p95/p99 wall time in ms plus the load average. Exits 1 when a p95 is >= 50 ms.

``--read-only`` runs a read-only copy of the plugin (as a marketplace install may be), so
bytecode can only come from the launcher's user cache (``pycache_prefix``); the warmup runs
fill it, and the numbers are the warm-cache ones.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parents[3] / "integrations" / "agent-plugins" / "bin" / "agentsentinel"
CASES = {
    "deny": {"harness": "generic", "tool": "Bash", "args": {"command": "psql -c 'DROP TABLE users'"}},
    "allow": {"harness": "generic", "tool": "Bash", "args": {"command": "ls"}},
}


def _pct(samples: list, q: float) -> float:
    return samples[min(len(samples) - 1, round(q * (len(samples) - 1)))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--read-only", action="store_true", help="measure a read-only copy of the plugin")
    args = ap.parse_args()
    launcher = LAUNCHER
    load = os.getloadavg() if hasattr(os, "getloadavg") else (float("nan"),) * 3
    print(f"launcher {LAUNCHER}; {os.cpu_count()} cores; load {load[0]:.2f} {load[1]:.2f} {load[2]:.2f}")
    status = 0
    with tempfile.TemporaryDirectory() as tmp:
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
        env.update(AGENTSENTINEL_CONFIG_DIR=f"{tmp}/cfg", AGENTSENTINEL_STATE_DIR=f"{tmp}/state")
        if args.read_only:
            copy = Path(tmp) / "plugin"
            shutil.copytree(LAUNCHER.parent.parent, copy, ignore=shutil.ignore_patterns("__pycache__"))
            for path in [copy, *copy.rglob("*")]:
                path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
            launcher = copy / "bin" / "agentsentinel"
            env.pop("XDG_CACHE_HOME", None)
            env["HOME"] = f"{tmp}/home"
            Path(env["HOME"]).mkdir()
            print("read-only plugin copy; bytecode cache under HOME")
        print(f"{'case':<8}{'p50':>8}{'p95':>8}{'p99':>8}  (ms, {args.runs} runs)")
        for name, payload in CASES.items():
            data = json.dumps(payload)
            samples = []
            for i in range(args.warmup + args.runs):
                t0 = time.perf_counter()
                subprocess.run([str(launcher), "check", "--harness", "generic"], input=data, text=True,
                               capture_output=True, env=env, check=False)
                if i >= args.warmup:
                    samples.append((time.perf_counter() - t0) * 1000)
            samples.sort()
            p50, p95, p99 = (_pct(samples, q) for q in (0.5, 0.95, 0.99))
            print(f"{name:<8}{p50:>8.1f}{p95:>8.1f}{p99:>8.1f}")
            if p95 >= 50:
                status = 1
        if args.read_only:
            for path in [copy, *copy.rglob("*")]:
                path.chmod(path.stat().st_mode | stat.S_IWUSR)
    print("PASS" if status == 0 else "FAIL", "(p95 target < 50 ms)")
    return status


if __name__ == "__main__":
    sys.exit(main())
