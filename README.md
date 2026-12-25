# Adaptive ML Inference Platform

A cloud-native inference platform that serves several neural network architectures. It uses model-aware request scheduling, adaptive batching, distributed workers, autoscaling and end-to-end observability, and is deployed on Google Kubernetes Engine.

> **Status: early development.** Implemented so far: a trained CNN, the model runtime, an inference API with a bounded queue, request deadlines, and FIFO, fixed-size and dynamic batching, plus benchmarks. The design and roadmap are below, and results are published only once they have been measured.

---

## Motivation

Serving a neural network well is not just a matter of wrapping it in an API. Throughput and tail latency depend on decisions the serving system makes for every request:

- **When to batch.** Larger batches use hardware more efficiently. But at low traffic, waiting for a batch to fill only adds latency.
- **What to batch together.** Text inputs vary in length. If you pad a 16-token request to match a 128-token one, most of the computation is wasted, and dense attention cost grows quadratically with sequence length.
- **Where to send work.** A worker with fewer queued requests is not always the one that will finish first.
- **When to scale.** CPU utilization can lag behind the signal that actually matters for inference, which is queue pressure.

Production systems such as NVIDIA Triton, TensorFlow Serving and the GKE Inference Gateway solve versions of these problems. This project builds those mechanisms from the ground up, so it can study a single question directly:

> **How can an inference platform maximize neural network throughput and resource utilization while maintaining prediction accuracy, reliability, and low tail latency under varying workloads?**

More specifically: can knowing a model's computational behavior (how its latency scales with batch size and input length) lead to better scheduling, routing and scaling decisions than workload-agnostic policies?

## Architecture

```mermaid
flowchart LR
    C[Clients / load generator] --> G[Gateway<br/>admission control]
    G --> R[Model-aware router]
    R --> W1[Vision workers<br/>CNN · ResNet]
    R --> W2[Text workers<br/>Transformer]
    R --> W3[Recommendation workers<br/>Two-tower]
    subgraph Worker
        Q[Per-model queue] --> S[Batching scheduler] --> E[Execution runtime<br/>PyTorch / ONNX Runtime]
    end
    W1 -.-> P[(Prometheus /<br/>Cloud Monitoring)]
    W2 -.-> P
    W3 -.-> P
    G -.-> T[(OpenTelemetry /<br/>Cloud Trace)]
    GCS[(Cloud Storage<br/>model weights)] --> W1 & W2 & W3
```

Each worker runs its own queue, batching scheduler and execution runtime. Each model family runs as its own deployment, so workloads scale independently.

## Workloads

Each model family raises a different serving problem:

| Model | Task / dataset | Serving challenge |
|---|---|---|
| CNN and small ResNet | Image classification, CIFAR-10 | Fixed-size inputs; how batching benefit differs with model cost |
| Transformer encoder (attention written by hand) | Sentiment classification, IMDb / SST-2 | Variable-length inputs; padding waste; quadratic attention cost |
| Two-tower recommender | Retrieval, MovieLens | Embedding precomputation, caching, nearest-neighbor search |
| U-Net *(optional)* | Image segmentation | Large spatial outputs and activation memory |

## Scheduling strategies

| Strategy | Behavior |
|---|---|
| FIFO, no batching | Process one request at a time |
| Fixed-size batching | Accumulate a set number of inputs, with a timeout |
| Dynamic batching | Dispatch when the maximum batch size or maximum wait time is reached |
| Length-aware batching | Group Transformer inputs of similar length |
| Adaptive batching | Choose batch size and wait time based on current workload |
| Deadline-aware batching | Take each request's latency budget into account |

**Profile-guided scheduling.** A profiler builds an empirical table of execution time by model, batch size and input length. The scheduler uses it to pick the most efficient batch that still meets the earliest deadline in the queue:

$$B^* = \arg\max_{B \in \mathcal{B}} \frac{B}{\hat{T}_{\text{exec}}(B)} \quad \text{subject to} \quad T_{\text{queue}} + T_{\text{wait}} + \hat{T}_{\text{exec}}(B) + T_{\text{net}} \le D$$

**Routing policies** compared: round robin, least outstanding requests, and estimated shortest completion time.

## Evaluation

Each experiment tests a hypothesis. None of the outcomes are assumed in advance.

| ID | Hypothesis |
|---|---|
| H1 | Dynamic batching improves maximum throughput within a latency budget compared with single-request execution. |
| H2 | Length-aware batching reduces wasted Transformer computation compared with naive padding. |
| H3 | Profile-guided scheduling improves tail latency under heterogeneous requests. |
| H4 | Workload-aware routing performs better than round robin under unequal worker loads. |
| H5 | Queue-based autoscaling handles some inference traffic patterns more efficiently than CPU-only autoscaling. |
| H6 | Model optimization reduces execution cost without unacceptable prediction-quality degradation. |

The primary metric is **goodput**: successful requests completed *within their deadline*, per second. It is reported alongside throughput, p50/p95/p99 latency, error and timeout rates, and padding ratio.

For fair comparisons, every experiment uses identical model weights, hardware and inputs; warms up before measuring; repeats runs and reports variance; records failed and timed-out requests; and checks that batched outputs match unbatched outputs. Local (Apple Silicon) results and cloud results are reported separately.

## Quickstart

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
source .venv/bin/activate

pytest -q                                   # tests (no trained model needed)
python -m models.vision.train               # train the CNN -> checkpoints/cnn/v1.pt
AIP_SCHEDULER=dynamic uvicorn gateway.api:app --port 8000   # serve it with dynamic batching

# in another terminal
python -m benchmarks.batch_size_study --device cpu
python -m benchmarks.workload_generator --rate 200 --duration 20 --deadline-ms 50
python -m benchmarks.scheduler_comparison --device cpu      # FIFO vs. fixed vs. dynamic
```

**Server settings** (environment variables): `AIP_SCHEDULER` (`fifo` | `fixed` | `dynamic`), `AIP_MAX_BATCH_SIZE`, `AIP_MAX_WAIT_MS`, `AIP_QUEUE_CAPACITY` (default 128), `AIP_DEFAULT_DEADLINE_MS` (default 100) and `AIP_DEVICE` (`cpu` | `mps`).

**Overload behavior:**

| Situation | Response |
|---|---|
| Queue full | `429 Too Many Requests` with `Retry-After`, returned immediately |
| Deadline passed while queued | `504`; the request is dropped before it uses any compute |
| Starting up or shutting down | `503`; on shutdown, readiness fails first and then queued work drains |

## Results

All numbers below were measured locally on **Apple M1 (8 GB), macOS 26.5, Python 3.12, PyTorch 2.16.0**. Cloud results will be reported separately. Raw data and environment details are in [`benchmarks/results/`](benchmarks/results/).

**Model:** `cnn:v1`, a 307,946-parameter CNN, reached **88.3% test accuracy** on CIFAR-10 after 20 epochs (best validation epoch 19).

### Batch size vs. throughput (engine only, no HTTP)
p50 of 300 forward passes per batch size, measured as 3 repeats × 100.

| Batch size | CPU p50 (ms) | CPU throughput (img/s) | MPS p50 (ms) | MPS throughput (img/s) |
|---:|---:|---:|---:|---:|
| 1 | 0.68 | 1,474 | 0.88 | 1,133 |
| 2 | 1.36 | 1,473 | 0.84 | 2,381 |
| 4 | 2.02 | 1,985 | 1.00 | 4,015 |
| 8 | 3.66 | 2,187 | 1.31 | 6,123 |
| 16 | 7.17 | 2,231 | 2.24 | 7,157 |
| 32 | 14.60 | 2,191 | 4.03 | 7,934 |

**Observations:**
- On CPU, batching improves throughput by only about 1.5×, and it plateaus around batch size 8.
- On the M1 GPU (MPS), batch size 1 is *slower* than on CPU, because kernel-launch overhead dominates. But throughput keeps scaling to about 7× by batch size 32.
- So how much batching helps depends on the hardware. This is the motivation for profile-guided scheduling.

### Baseline: FIFO serving, no batching (CPU, end to end over HTTP)
Poisson arrivals, 20 s per load level, 50 ms deadline, a single run per level.

| Offered load (req/s) | Throughput (req/s) | Goodput (req/s) | p50 (ms) | p99 (ms) | Mean server queue wait (ms) |
|---:|---:|---:|---:|---:|---:|
| 50 | 49.9 | 49.9 | 7.3 | 14.0 | 1.1 |
| 200 | 196.9 | 196.8 | 4.0 | 11.2 | 1.1 |
| 400 | 392.6 | 392.6 | 2.9 | 7.5 | 1.0 |
| 600 | 587.6 | 585.2 | 4.2 | 31.3 | 3.4 |
| 800 | 757.7 | 256.3 | 181.7 | 868.2 | 246.1 |
| 1000* | 572.8 | 3.3 | 7,630 | 10,672 | 6,540 |

\* The load generator fell behind schedule at 1000 req/s (p99 send lag 89 ms), and the run had 2,246 client timeouts. Treat that row as qualitative only.

**Observations:**
- Past about 600 req/s, the single-request server saturates. Requests queue without bound, and **goodput collapses** even though raw throughput stays high: at 800 req/s, two-thirds of responses miss their deadline.
- The server has no admission control or batching yet, which is what the next stage adds.
- The client runs on the same machine as the server, so absolute latencies include contention between the two.

### Scheduler comparison: FIFO vs. fixed-size vs. dynamic batching (CPU, H1)
Each policy runs in its own server process with the same weights, inputs, seed, queue capacity (128) and 50 ms deadline. Load is Poisson, 15 s per level, a single run per level ([raw data](benchmarks/results/scheduler_comparison_cpu.json)).

**Goodput** (responses within 50 ms, per second):

| Offered (req/s) | FIFO | Fixed (16, 20 ms) | Dynamic (16, 2 ms) | Dynamic (32, 5 ms) |
|---:|---:|---:|---:|---:|
| 200 | 197 | 196 | 197 | 197 |
| 400 | 393 | 391 | 393 | 391 |
| 600 | 583 | 575 | 588 | 586 |
| 800 | 686 | 773 | 771 | 775 |
| 1000 | 253 | 960 | 968 | 954 |
| 1200 | 79* | 1,059 | 1,109 | 1,091* |

**Latency, p50 / p99 in ms** (mean batch size in parentheses):

| Offered (req/s) | FIFO | Fixed (16, 20 ms) | Dynamic (16, 2 ms) | Dynamic (32, 5 ms) |
|---:|---:|---:|---:|---:|
| 200 | 3.6 / 9.6 (1.0) | 23.9 / 38.7 (6.0) | 6.9 / 12.9 (1.9) | 10.6 / 16.8 (2.7) |
| 800 | 26.3 / 82.3 (1.0) | 20.1 / 51.7 (15.1) | 6.4 / 60.1 (4.6) | 9.6 / 51.7 (6.7) |
| 1200 | 51.6 / 98.2 (1.0)* | 22.2 / 76.2 (15.9) | 13.8 / 71.4 (10.7) | 15.4 / 82.9 (14.0)* |

\* The load generator fell behind schedule at this level, so treat it as qualitative. Above 1,200 req/s every configuration's runs were invalid, because the client and server compete for the same 8 CPU cores. That is a limit of the test setup, not a measured server capacity.

**Observations:**
- **H1 is supported on this setup.** Peak goodput rose from **686 req/s (FIFO) to 1,109 req/s (dynamic, 16, 2 ms)**, about 1.6× more.
- **Batching costs latency at low load.** At 200 req/s, FIFO answers in 3.6 ms (p50), while the fixed policy waits for its 20 ms timer (23.9 ms p50) and gains nothing. Dynamic batching with a short wait pays only about 3 ms extra.
- **Batches grow with load on their own.** The dynamic policy's mean batch size went from 1.9 at 200 req/s to 10.7 at 1,200 req/s, because requests pile up while the previous batch executes.
- **Checking the deadline only at dispatch isn't enough.** At 1,000 req/s, FIFO completed 10,276 requests but only 3,809 on time. Many requests were dispatched just *before* their deadline and finished just *after* it. A scheduler that predicts execution time would skip those (deadline-aware and profile-guided scheduling, both later on the roadmap).
- With a capacity of 128, overload showed up mostly as `504`s, not `429`s. A full queue takes longer than 50 ms to drain, so requests expire before the queue ever fills. Sizing the queue to the deadline (Little's law) is future tuning work.
- An M1 GPU (MPS) run is in [`scheduler_comparison_mps.json`](benchmarks/results/scheduler_comparison_mps.json), but most of its load levels were flagged invalid. The machine was under memory pressure (about 5 GB of swap in use), so it isn't summarized here, and it will be rerun on a quieter machine.

## Technology

**ML:** PyTorch, NumPy, ONNX Runtime, FAISS
**Serving:** Python asyncio, FastAPI, gRPC / Protocol Buffers
**Infrastructure:** Docker, Kubernetes (GKE), Artifact Registry, Cloud Storage, Cloud Build, Terraform
**Observability:** Prometheus, Google Cloud Managed Service for Prometheus, OpenTelemetry, Cloud Trace, Cloud Logging
**Testing:** pytest, Locust / custom async load generator

## Roadmap

**Release 1: local platform**
- [x] CNN model, model interface and baseline inference API
- [x] Async queues, request deadlines, bounded queues, dynamic batching
- [ ] Transformer workload with length-aware batching
- [ ] Containerized multi-worker setup, Kubernetes manifests, Prometheus metrics
- [ ] Reproducible benchmarks and technical write-up

**Release 2: cloud-native platform**
- [ ] Multi-worker model-aware routing and fault handling
- [ ] GKE deployment with Artifact Registry, Cloud Storage and Cloud Build
- [ ] Managed Prometheus, Cloud Trace and queue-based autoscaling
- [ ] Profile-guided dynamic batching and recommendation model
- [ ] Quantization experiments, final benchmarks and research report

## Prior work

This project is an independent implementation and evaluation of ideas from the following systems and papers:

- **NVIDIA Triton Inference Server**: dynamic batching and concurrent model execution.
- C. Olston et al., *TensorFlow-Serving: Flexible, High-Performance ML Serving*, 2017.
- D. Crankshaw et al., *Clipper: A Low-Latency Online Prediction Serving System*, NSDI 2017.
- A. Gujarati et al., *Serving DNNs like Clockwork: Performance Predictability from the Bottom Up*, OSDI 2020.
- G.-I. Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022.
- W. Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023.
- **Google Kubernetes Engine Inference Gateway** and GKE inference best practices; **Vertex AI**.
- A. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.
- K. He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
- P. Covington, J. Adams, E. Sargin, *Deep Neural Networks for YouTube Recommendations*, RecSys 2016.
- O. Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
- B. Beyer et al., *Site Reliability Engineering*, O'Reilly 2016.

The recommendation model is a simplified, independent implementation inspired by published work. It is not a reproduction of any production system.
