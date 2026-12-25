"""Compare scheduling policies under identical load (tests hypothesis H1).

    python -m benchmarks.scheduler_comparison --device cpu
    python -m benchmarks.scheduler_comparison --device mps --rates 200,400,800,1600

For each scheduler configuration it:
    1. starts a fresh server process with that configuration,
    2. waits until /readyz says the model is loaded and warmed up,
    3. sweeps the offered load (Poisson arrivals, open loop), and
    4. stops the server.

Fairness: every configuration uses the same model weights, device, input
images, random seed, deadline, queue capacity and load levels. Only the
scheduling policy changes.

H1: "Dynamic batching improves maximum throughput within a latency budget
compared with single-request execution." The headline number per policy is
its peak goodput (requests answered within the deadline, per second).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

from benchmarks.env_info import environment
from benchmarks.workload_generator import load_payloads, run as run_load

# (label, scheduler policy, max_batch_size, max_wait_ms)
CONFIGS = [
    ("fifo",           "fifo",    1,  0.0),
    ("fixed-16-20ms",  "fixed",   16, 20.0),
    ("dynamic-16-2ms", "dynamic", 16, 2.0),
    ("dynamic-32-5ms", "dynamic", 32, 5.0),
]


def start_server(port: int, device: str, policy: str, max_batch: int, max_wait_ms: float,
                 queue_capacity: int) -> subprocess.Popen:
    env = {**os.environ, "AIP_DEVICE": device, "AIP_SCHEDULER": policy,
           "AIP_MAX_BATCH_SIZE": str(max_batch), "AIP_MAX_WAIT_MS": str(max_wait_ms),
           "AIP_QUEUE_CAPACITY": str(queue_capacity)}
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "gateway.api:app", "--port", str(port),
         "--log-level", "warning", "--no-access-log"],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    url = f"http://127.0.0.1:{port}/readyz"
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early: {proc.stderr.read().decode()[-2000:]}")
        try:
            if httpx.get(url, timeout=1).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("server did not become ready in 60 s")


def stop_server(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cpu")
    p.add_argument("--rates", default="200,400,600,800,1000,1200,1500,2000")
    p.add_argument("--duration", type=float, default=15.0, help="seconds of load per rate")
    p.add_argument("--deadline-ms", type=float, default=50.0)
    p.add_argument("--queue-capacity", type=int, default=128)
    p.add_argument("--configs", default=",".join(c[0] for c in CONFIGS))
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    rates = [float(r) for r in args.rates.split(",")]
    wanted = set(args.configs.split(","))
    payloads = load_payloads(Path("data"), 256, args.seed)
    url = f"http://127.0.0.1:{args.port}/v1/models/cnn/versions/v1:predict"

    results = []
    for label, policy, max_batch, max_wait in CONFIGS:
        if label not in wanted:
            continue
        print(f"\n=== {label} on {args.device} ===")
        proc = start_server(args.port, args.device, policy, max_batch, max_wait, args.queue_capacity)
        try:
            for rate in rates:
                s = asyncio.run(run_load(url, rate, args.duration, args.deadline_ms,
                                         payloads, timeout_s=10.0, seed=args.seed))
                results.append({"config": label, "policy": policy, "max_batch_size": max_batch,
                                "max_wait_ms": max_wait, **s})
                print(f"  rate {rate:6.0f}  goodput {s['goodput_rps']:7.1f}  throughput {s['throughput_rps']:7.1f}  "
                      f"p50 {s.get('p50_ms', float('nan')):8.1f}  p99 {s.get('p99_ms', float('nan')):8.1f} ms  "
                      f"batch {s.get('mean_batch_size', 0):5.1f}  429 {s['rejected_429']:5d}  "
                      f"504 {s['expired_504']:5d}  {'' if s['valid'] else 'INVALID (client lag)'}")
                time.sleep(2.0)  # let any leftover queue drain before the next level
        finally:
            stop_server(proc)

    # Headline: peak goodput per configuration (valid runs only).
    print("\nPeak goodput (valid runs, deadline "
          f"{args.deadline_ms:.0f} ms):")
    summary = {}
    for label, *_ in CONFIGS:
        runs = [r for r in results if r["config"] == label and r["valid"]]
        if runs:
            best = max(runs, key=lambda r: r["goodput_rps"])
            summary[label] = {"peak_goodput_rps": best["goodput_rps"], "at_offered_rps": best["offered_rate_rps"]}
            print(f"  {label:16s} {best['goodput_rps']:8.1f} req/s  (at offered {best['offered_rate_rps']:.0f})")

    out = args.out or Path("benchmarks/results") / f"scheduler_comparison_{args.device}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "study": "scheduler_comparison", "device": args.device,
        "settings": {"rates": rates, "duration_s": args.duration, "deadline_ms": args.deadline_ms,
                     "queue_capacity": args.queue_capacity, "seed": args.seed,
                     "model": "cnn:v1", "num_payloads": 256},
        "environment": environment(), "peak_goodput": summary, "runs": results,
    }, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
