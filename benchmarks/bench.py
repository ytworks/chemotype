"""Repeat a scaf command and report the distribution of its timings.

    python benchmarks/bench.py --repeats 30 --warmup 1 -- \
        search --queries q --index idx --engine gpu --out /tmp/run

The command is run through the real CLI in a fresh process each time (start-up
included), with --force so that the output directory is rewritten. Prints one
JSON object: p50/p95/min/max of the wall time and of every entry of the
command's own `timings`, plus peak memory and the last result.
"""

import argparse
import json
import statistics
import subprocess
import sys
import time


def percentile(values, q):
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def summary(values):
    return {"p50": round(percentile(values, 0.5), 3), "p95": round(percentile(values, 0.95), 3),
            "min": round(min(values), 3), "max": round(max(values), 3),
            "mean": round(statistics.fmean(values), 3), "n": len(values)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--label", default="")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = [c for c in a.command if c != "--"]
    if "--force" not in cmd and cmd[0] in ("search", "scan", "build", "cluster", "export"):
        cmd.append("--force")
    argv = [sys.executable, "-m", "chemotype.cli", "--quiet", *cmd]
    walls, results = [], []
    for i in range(a.warmup + a.repeats):
        started = time.perf_counter()
        proc = subprocess.run(argv, capture_output=True, text=True)
        wall = time.perf_counter() - started
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        if not result.get("ok"):
            print(json.dumps({"label": a.label, "failed": result}))
            sys.exit(1)
        if i >= a.warmup:
            walls.append(wall)
            results.append(result)
    out = {"label": a.label, "command": " ".join(cmd), "wall_s": summary(walls)}
    for key in results[0].get("timings", {}):
        out[key] = summary([r["timings"][key] for r in results])
    out["peak_rss_mb_main"] = max(r["peak_rss_mb"]["main"] for r in results)
    out["peak_rss_mb_largest_worker"] = max(r["peak_rss_mb"]["largest_worker"] for r in results)
    last = results[-1]
    out["last"] = {k: last.get(k) for k in ("engine", "engine_reason", "gpu_devices", "gpu_memory_pool_mb",
                                           "workers", "pairs_possible", "pairs_within_bounds", "pairs_per_s",
                                           "group_scaffold_hits", "group_compound_rows", "gpu_blocks_on_cpu",
                                           "rows_per_s", "input_rows", "unique_scaffolds") if k in last}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
