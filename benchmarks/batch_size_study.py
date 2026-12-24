"""Batch-size study: how do latency and throughput change with batch size?

This measures the *engine only* (no HTTP, no queueing), which isolates the
compute behavior that every scheduling decision is built on.

    python -m benchmarks.batch_size_study --device cpu
    python -m benchmarks.batch_size_study --device mps

For each batch size B it reports:
    p50/p95 latency of one forward pass (ms)
    throughput = B / p50 latency (images/s)
    per-image latency = p50 / B (ms)

Expected shape (a hypothesis to check, not a given): throughput rises with B,
and per-call latency rises too, but more slowly than B, until the hardware saturates.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from benchmarks.env_info import environment
from runtime.model_loader import load_model
from runtime.torch_engine import TorchEngine


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (q in [0, 100])."""
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round(q / 100 * len(s) + 0.5)) - 1))
    return s[k]


def run(model_name: str, version: str, device: str, batch_sizes: list[int],
        warmup: int, iterations: int, repeats: int) -> dict:
    lm = load_model(model_name, version, device)
    engine = TorchEngine(lm)
    shape = lm.metadata.get("input_shape", [3, 32, 32])
    gen = torch.Generator().manual_seed(0)

    rows = []
    for b in batch_sizes:
        x = torch.randn(b, *shape, generator=gen)
        for _ in range(warmup):
            engine.predict(x)
        # Several independent repeats, so we can report run-to-run variation.
        repeat_p50s, all_lat = [], []
        for _ in range(repeats):
            lat = [engine.predict(x).execution_ms for _ in range(iterations)]
            repeat_p50s.append(statistics.median(lat))
            all_lat.extend(lat)
        p50 = statistics.median(all_lat)
        rows.append({
            "batch_size": b,
            "p50_ms": round(p50, 4),
            "p95_ms": round(percentile(all_lat, 95), 4),
            "per_image_ms": round(p50 / b, 4),
            "throughput_img_per_s": round(b / (p50 / 1000), 1),
            "p50_ms_across_repeats_stdev": round(statistics.stdev(repeat_p50s), 4) if repeats > 1 else 0.0,
            "samples": len(all_lat),
        })
        r = rows[-1]
        print(f"B={b:3d}  p50 {r['p50_ms']:8.3f} ms  p95 {r['p95_ms']:8.3f} ms  "
              f"per-image {r['per_image_ms']:7.3f} ms  throughput {r['throughput_img_per_s']:9.1f} img/s")

    return {
        "study": "batch_size",
        "model": {"name": lm.name, "version": lm.version,
                  "num_parameters": lm.metadata.get("num_parameters")},
        "device": str(lm.device),
        "settings": {"warmup": warmup, "iterations": iterations, "repeats": repeats},
        "environment": environment(),
        "results": rows,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="cnn")
    p.add_argument("--version", default="v1")
    p.add_argument("--device", default="cpu", help="cpu | mps | cuda")
    p.add_argument("--batch-sizes", default="1,2,4,8,16,32")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    result = run(args.model, args.version, args.device,
                 [int(b) for b in args.batch_sizes.split(",")],
                 args.warmup, args.iterations, args.repeats)
    out = args.out or Path("benchmarks/results") / f"batch_size_{args.model}_{args.version}_{args.device}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
