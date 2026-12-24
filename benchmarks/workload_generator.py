"""Open-loop load generator: send requests at a target rate and measure what users see.

    python -m benchmarks.workload_generator --rate 50 --duration 30 --deadline-ms 50

Open-loop vs closed-loop:
    A closed-loop client waits for each response before sending the next
    request, so a slow server automatically slows the client down. That hides
    overload. An open-loop client sends on a fixed schedule no matter how the
    server is doing, like real independent users. Queues then grow when the
    server can't keep up, which is exactly what we want to observe.

Arrivals are a Poisson process: the gaps between requests are exponentially
distributed with mean 1/rate. This is the standard model for independent users.

Reported:
    throughput   successful responses per second
    goodput      successful responses that finished within the deadline, per second
    p50/p95/p99  end-to-end client latency
    server-side  mean queue_ms vs execution_ms (where the time went)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from pathlib import Path

import httpx

from benchmarks.batch_size_study import percentile
from benchmarks.env_info import environment
from runtime.preprocessing import pil_to_base64_png


def load_payloads(data_dir: Path, n: int, seed: int) -> list[str]:
    """Pre-encode n real CIFAR-10 test images so encoding cost isn't measured."""
    from torchvision import datasets
    test = datasets.CIFAR10(data_dir, train=False, download=True)
    idx = random.Random(seed).sample(range(len(test)), n)
    return [pil_to_base64_png(test[i][0]) for i in idx]


async def run(url: str, rate: float, duration: float, deadline_ms: float,
              payloads: list[str], timeout_s: float, seed: int) -> dict:
    rng = random.Random(seed)
    records: list[dict] = []

    async with httpx.AsyncClient(timeout=timeout_s,
                                 limits=httpx.Limits(max_connections=1000)) as client:
        async def one(payload: str) -> None:
            t0 = time.perf_counter()
            rec = {"ok": False}
            try:
                r = await client.post(url, json={"image_b64": payload})
                rec["status"] = r.status_code
                if r.status_code == 200:
                    rec["ok"] = True
                    rec["server"] = r.json()["timing"]
            except httpx.TimeoutException:
                rec["status"] = "timeout"
            except httpx.HTTPError as exc:
                rec["status"] = type(exc).__name__
            rec["latency_ms"] = (time.perf_counter() - t0) * 1000
            records.append(rec)

        tasks, start = [], time.perf_counter()
        next_send = start
        while next_send - start < duration:
            delay = next_send - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(one(rng.choice(payloads))))
            next_send += rng.expovariate(rate)  # Poisson arrivals
        send_window = time.perf_counter() - start
        await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - start

    ok = [r for r in records if r["ok"]]
    lat = [r["latency_ms"] for r in ok]
    on_time = [r for r in ok if r["latency_ms"] <= deadline_ms]
    summary = {
        "offered_rate_rps": rate,
        "sent": len(records),
        "succeeded": len(ok),
        "failed": len(records) - len(ok),
        "within_deadline": len(on_time),
        "elapsed_s": round(elapsed, 3),
        "send_window_s": round(send_window, 3),
        "throughput_rps": round(len(ok) / elapsed, 2),
        "goodput_rps": round(len(on_time) / elapsed, 2),
        "deadline_ms": deadline_ms,
    }
    if lat:
        summary.update({
            "p50_ms": round(percentile(lat, 50), 3),
            "p95_ms": round(percentile(lat, 95), 3),
            "p99_ms": round(percentile(lat, 99), 3),
            "max_ms": round(max(lat), 3),
            "server_mean_queue_ms": round(statistics.mean(r["server"]["queue_ms"] for r in ok), 3),
            "server_mean_execution_ms": round(statistics.mean(r["server"]["execution_ms"] for r in ok), 3),
        })
    errors: dict = {}
    for r in records:
        if not r["ok"]:
            errors[str(r["status"])] = errors.get(str(r["status"]), 0) + 1
    summary["errors"] = errors
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="cnn")
    p.add_argument("--version", default="v1")
    p.add_argument("--rate", type=float, default=50.0, help="offered load, requests/second")
    p.add_argument("--duration", type=float, default=30.0, help="seconds of sending")
    p.add_argument("--deadline-ms", type=float, default=50.0)
    p.add_argument("--timeout-s", type=float, default=30.0)
    p.add_argument("--num-payloads", type=int, default=256)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--label", default="", help="free-form tag saved with the result, e.g. 'fifo'")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    url = f"{args.host}/v1/models/{args.model}/versions/{args.version}:predict"
    payloads = load_payloads(args.data_dir, args.num_payloads, args.seed)
    summary = asyncio.run(run(url, args.rate, args.duration, args.deadline_ms,
                              payloads, args.timeout_s, args.seed))
    print(json.dumps(summary, indent=2))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "study": "load_test", "label": args.label, "url": url,
            "settings": {k: str(v) for k, v in vars(args).items()},
            "environment": environment(), "summary": summary,
        }, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
