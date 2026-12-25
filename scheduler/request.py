"""The unit of work that flows through every scheduler.

An InferenceRequest is created by the HTTP handler, waits in a scheduler's
queue, gets grouped into a batch, and is finally completed through its
`future`. The handler simply `await`s that future. This is the
producer-consumer pattern: handlers produce requests, the scheduler consumes them.

All times use time.perf_counter(), a monotonic clock in seconds. Wall-clock
time can jump (NTP adjustments), which would corrupt latency math.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import torch


@dataclass
class InferenceRequest:
    # Fields from the project spec (section 4).
    request_id: str
    model_name: str
    model_version: str
    arrival_time: float   # when the server received it (perf_counter seconds)
    deadline: float       # absolute time by which the answer is useful
    input_data: torch.Tensor  # preprocessed input, e.g. 3 x 32 x 32 for an image
    input_length: int = 1     # 1 for images; the token count for text (Step 3)
    # Completed by the scheduler with an InferenceResult or an exception.
    future: asyncio.Future | None = field(default=None, repr=False)


@dataclass
class InferenceResult:
    probabilities: torch.Tensor  # this request's own row of the batch output
    label: int
    batch_size: int              # how many requests shared the forward pass
    dispatch_time: float         # when its batch left the queue (perf_counter seconds)
    execution_ms: float          # forward-pass time of the whole batch


class DeadlineExceeded(Exception):
    """The request's deadline passed while it was still queued, so it was never run."""


class SchedulerStopped(Exception):
    """The scheduler shut down before this request could run."""
