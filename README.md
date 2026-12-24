# Adaptive ML Inference Platform

A cloud-native inference platform that serves several neural network architectures. It uses model-aware request scheduling, adaptive batching, distributed workers, autoscaling and end-to-end observability, and is deployed on Google Kubernetes Engine.

> **Status: early development.** The design and roadmap are below. Features are checked off as they are implemented, and results are published only once they have been measured.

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

## Results

*No results yet. Measured results will be published here, and in `docs/benchmark_report.md`, as experiments are completed.*

## Technology

**ML:** PyTorch, NumPy, ONNX Runtime, FAISS
**Serving:** Python asyncio, FastAPI, gRPC / Protocol Buffers
**Infrastructure:** Docker, Kubernetes (GKE), Artifact Registry, Cloud Storage, Cloud Build, Terraform
**Observability:** Prometheus, Google Cloud Managed Service for Prometheus, OpenTelemetry, Cloud Trace, Cloud Logging
**Testing:** pytest, Locust / custom async load generator

## Roadmap

**Release 1: local platform**
- [ ] CNN model, model interface and baseline inference API
- [ ] Async queues, request deadlines, bounded queues, dynamic batching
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
