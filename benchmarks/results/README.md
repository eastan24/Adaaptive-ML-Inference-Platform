# Benchmark results

Every file here was produced by a script in `benchmarks/`. Each JSON file records the environment it ran in (hardware, OS, Python and PyTorch versions, model version and settings). Results from different environments, such as local Apple Silicon CPU, local MPS and cloud nodes, are never mixed in one comparison.

## Reproducing

```bash
# 1. Train the model (writes checkpoints/cnn/v1.pt)
python -m models.vision.train

# 2. Engine-only batch-size study, one run per device
python -m benchmarks.batch_size_study --device cpu
python -m benchmarks.batch_size_study --device mps

# 3. End-to-end load test against the FIFO (no batching) API
uvicorn gateway.api:app --port 8000          # in one terminal
python -m benchmarks.workload_generator --rate 50 --duration 30 --deadline-ms 50 \
    --label fifo --out benchmarks/results/load_fifo_r50.json

# 4. Scheduler comparison (starts and stops its own servers on port 8100)
python -m benchmarks.scheduler_comparison --device cpu
python -m benchmarks.scheduler_comparison --device mps
```

## Files

| File | Produced by | What it measures |
|---|---|---|
| `batch_size_<model>_<version>_<device>.json` | `batch_size_study.py` | Forward-pass latency and throughput vs. batch size (engine only) |
| `load_<label>_r<rate>.json` | `workload_generator.py` | End-to-end latency percentiles, throughput and goodput under Poisson load |
| `scheduler_comparison_<device>.json` | `scheduler_comparison.py` | FIFO vs. fixed vs. dynamic batching under identical load: goodput, latency, batch size, 429/504 counts |

Note: the `load_fifo_r*.json` files are from Step 1, when the server had no queue bound or deadlines, so they show unbounded queue growth. The FIFO rows in `scheduler_comparison_*.json` use the Step 2 server, with a bounded queue (capacity 128) and 50 ms deadlines.
