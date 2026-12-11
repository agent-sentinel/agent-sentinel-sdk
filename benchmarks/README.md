# check latency benchmark

`agentsentinel-runtime check` runs before every agent tool call, so its wall time
is the cost the plugin adds to each call.

## Method

```
uv run python benchmarks/check_latency.py --runs 200
```

Two paths, 200 runs per case after 5 warmup runs, hook payload on stdin, throwaway
config and state dirs. Cases: `deny` (`DROP TABLE`), `allow` (`ls`), `approve`
(`terraform apply`).

- **Shipped path (the published claim).** Plugins never use the console script;
  they run the bundled package with `python -S`. The benchmark runs
  `<python> -S -c "import sys; sys.path.insert(0, <sdk dir>); from agentsentinel_local.entry import main; sys.exit(main(['check','--harness','generic']))"`.
  Target: p95 < 50 ms.
- **Console script (informational).** The installed `agentsentinel-runtime` entry
  point of an editable dev install, which also pays for `site` and the editable finder.
- Baseline: `python -S -c pass`.
- Wall time per spawn (process start to exit), p50 / p95 / p99 in ms. Warm: bytecode
  cached and page cache hot. `PYTHONDONTWRITEBYTECODE` must be unset; with it every
  run recompiles the modules and is roughly 25 ms slower.

## Result (2026-12-10)

Linux 7.3 x86_64, 20 cores, Python 3.15.2, load average 4.1 at start, bytecode warm.

```
python 3.15.2 on Linux-7.3.0-11-generic-x86_64-with-glibc2.44; 20 cores; load 4.1; 200 runs/case, 5 warmup
baseline                     p50     p95     p99  (ms)  python -S -c pass
                             8.6    10.9    12.5
shipped (python -S)          p50     p95     p99  (ms)
  deny                      32.7    46.9    51.0
  allow                     32.2    48.1    51.2
  approve                   34.5    52.9    60.6
console script (info)        p50     p95     p99  (ms)
  deny                      43.3    67.3    71.4
  allow                     36.4    57.6    63.0
  approve                   39.5    61.4    65.5
FAIL (shipped path p95 target < 50 ms)
```

Shipped path: deny and allow meet p95 < 50 ms; approve is 52.9 ms (it writes the
allow-once token, which imports `tempfile` and `secrets`). Largest remaining import
costs (`-X importtime`): `json` + `re` (about 5 ms), `engine` (about 8 ms: detectors,
policy, yaml_lite), `allow_once`/`state` (about 3 ms), `hashlib` (about 1 ms).

## Limits

- The pass/fail gate is the shipped path's `deny` and `allow` p95 < 50 ms. `approve`
  is printed for information: it writes the allow-once token, which costs extra.
- The 2.0 s evaluation deadline uses `SIGALRM` on POSIX. On Windows it uses a timer
  thread and `interrupt_main`, which cannot interrupt a blocking console or pipe
  read, so a stdin that never closes can outlive the deadline there.
