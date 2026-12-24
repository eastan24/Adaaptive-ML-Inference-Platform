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
```

## Files

| File | Produced by | What it measures |
|---|---|---|
| `batch_size_<model>_<version>_<device>.json` | `batch_size_study.py` | Forward-pass latency and throughput vs. batch size (engine only) |
| `load_<label>_r<rate>.json` | `workload_generator.py` | End-to-end latency percentiles, throughput and goodput under Poisson load |
