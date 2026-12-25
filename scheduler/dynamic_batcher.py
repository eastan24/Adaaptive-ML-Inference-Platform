"""Batching scheduler: decides WHEN to run the model and on WHICH requests.

    handlers ──put──► bounded asyncio.Queue ──► _run loop ──► execution thread
                                                  │              TorchEngine.predict(stacked batch)
                                                  └── completes each request's future with its row

The batching rule (the same idea as Triton's dynamic batcher):
    1. Wait for the first request.
    2. Keep adding requests until the batch has `max_batch_size` requests,
       OR `max_wait_ms` has passed since the FIRST request arrived.
    3. Drop requests whose deadline has already passed, then run the rest as
       one batch on the execution thread.
    4. Repeat. Requests that arrive while a batch is executing wait in the
       queue and form the next batch. Under heavy load, batches fill
       naturally without any waiting.

The wait window is measured from the first request's *arrival*, not from when
the loop picks it up. If that request already spent longer than
`max_wait_ms` queued behind a running batch, we don't make it wait again; we
only drain what is already queued.

Policies are just settings of this one class (see `build_scheduler`):
    fifo     max_batch_size=1, max_wait_ms=0     one request at a time (baseline)
    fixed    max_batch_size=N, long timeout      wait to fill a predetermined batch size
    dynamic  max_batch_size=N, short max wait    dispatch at max size or max wait
Running all three through the same code path keeps the comparison fair: the
only thing that differs is the policy.

Backpressure: the queue is bounded. `try_enqueue` refuses new work when it
is full, so the server answers "busy" immediately (HTTP 429) instead of letting
the queue, and everyone's latency, grow without limit. That unbounded growth
is the collapse measured in Step 1.
"""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from scheduler.deadline_manager import DeadlineManager
from scheduler.request import DeadlineExceeded, InferenceRequest, InferenceResult, SchedulerStopped


class BatchScheduler:
    def __init__(
        self,
        engine,                      # anything with .predict(batch) -> BatchResult (runtime/torch_engine.py)
        *,
        max_batch_size: int,
        max_wait_ms: float,
        queue_capacity: int,
        policy: str = "dynamic",
    ) -> None:
        if max_batch_size < 1 or queue_capacity < 1 or max_wait_ms < 0:
            raise ValueError("max_batch_size and queue_capacity must be >= 1; max_wait_ms >= 0")
        self.engine = engine
        self.max_batch_size = max_batch_size
        self.max_wait_s = max_wait_ms / 1000.0
        self.queue_capacity = queue_capacity
        self.policy = policy
        self.queue: asyncio.Queue[InferenceRequest] = asyncio.Queue(maxsize=queue_capacity)
        # The "separate execution path": exactly one thread runs the model, so
        # one batch executes at a time and the event loop never blocks on compute.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"exec-{policy}")
        self._task: asyncio.Task | None = None
        self._accepting = False
        self._in_flight = 0
        # Counters (exported as Prometheus metrics in a later step).
        self.stats = {"enqueued": 0, "rejected": 0, "expired": 0, "cancelled": 0,
                      "failed": 0, "completed": 0, "batches": 0}

    # ── lifecycle ────────────────────────────────────────────────────────────
    def start(self) -> None:
        self._accepting = True
        self._task = asyncio.create_task(self._run(), name=f"scheduler-{self.policy}")

    async def stop(self, drain_timeout_s: float = 5.0) -> None:
        """Graceful shutdown: stop accepting, let queued work finish, then stop.
        (In Kubernetes this runs when a pod is terminated, so in-flight users
        get answers instead of dropped connections.)"""
        self._accepting = False
        deadline = time.perf_counter() + drain_timeout_s
        while (not self.queue.empty() or self._in_flight) and time.perf_counter() < deadline:
            await asyncio.sleep(0.005)
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        while not self.queue.empty():  # anything left after the drain timeout
            req = self.queue.get_nowait()
            if not req.future.done():
                req.future.set_exception(SchedulerStopped("server shutting down"))
        self._executor.shutdown(wait=True)

    # ── admission ────────────────────────────────────────────────────────────
    def try_enqueue(self, req: InferenceRequest) -> bool:
        """Non-blocking enqueue. False means "full" (or stopping): reject the request."""
        if not self._accepting:
            return False
        try:
            self.queue.put_nowait(req)
        except asyncio.QueueFull:
            self.stats["rejected"] += 1
            return False
        self.stats["enqueued"] += 1
        return True

    @property
    def queue_depth(self) -> int:
        return self.queue.qsize()

    # ── the scheduling loop ──────────────────────────────────────────────────
    async def _collect_batch(self) -> list[InferenceRequest]:
        first = await self.queue.get()           # sleep until there is work
        batch = [first]
        window_end = first.arrival_time + self.max_wait_s
        while len(batch) < self.max_batch_size:
            remaining = window_end - time.perf_counter()
            if remaining <= 0:
                # Window closed: take whatever is already queued, but don't wait.
                try:
                    batch.append(self.queue.get_nowait())
                    continue
                except asyncio.QueueEmpty:
                    break
            try:
                batch.append(await asyncio.wait_for(self.queue.get(), timeout=remaining))
            except TimeoutError:
                break
        return batch

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            batch = await self._collect_batch()
            self._in_flight = len(batch)
            try:
                await self._execute(loop, batch)
            finally:
                self._in_flight = 0

    async def _execute(self, loop, batch: list[InferenceRequest]) -> None:
        # Skip requests whose client already gave up (the handler was cancelled).
        cancelled = [r for r in batch if r.future.done()]
        self.stats["cancelled"] += len(cancelled)
        batch = [r for r in batch if not r.future.done()]

        # Cancel queued work that can no longer meet its deadline.
        now = time.perf_counter()
        live, expired = DeadlineManager.split_expired(batch, now)
        for r in expired:
            r.future.set_exception(DeadlineExceeded(f"deadline passed after "
                                                    f"{(now - r.arrival_time) * 1000:.1f} ms in queue"))
        self.stats["expired"] += len(expired)
        if not live:
            return

        x = torch.stack([r.input_data for r in live])   # N x C x H x W
        dispatch_time = time.perf_counter()
        try:
            result = await loop.run_in_executor(self._executor, self.engine.predict, x)
        except Exception as exc:
            # A failing batch must fail its requests loudly, never leave them hanging.
            for r in live:
                if not r.future.done():
                    r.future.set_exception(exc)
            self.stats["failed"] += len(live)
            return

        self.stats["batches"] += 1
        for i, r in enumerate(live):   # row i of the output belongs to request i
            if not r.future.done():
                r.future.set_result(InferenceResult(
                    probabilities=result.probabilities[i],
                    label=int(result.labels[i]),
                    batch_size=len(live),
                    dispatch_time=dispatch_time,
                    execution_ms=result.execution_ms,
                ))
        self.stats["completed"] += len(live)


# Default settings per policy. max_batch_size / max_wait_ms can be overridden.
POLICY_DEFAULTS = {
    "fifo":    {"max_batch_size": 1,  "max_wait_ms": 0.0},
    "fixed":   {"max_batch_size": 16, "max_wait_ms": 20.0},
    "dynamic": {"max_batch_size": 16, "max_wait_ms": 2.0},
}


def build_scheduler(policy: str, engine, *, queue_capacity: int,
                    max_batch_size: int | None = None, max_wait_ms: float | None = None) -> BatchScheduler:
    if policy not in POLICY_DEFAULTS:
        raise ValueError(f"unknown scheduler policy {policy!r}; choose from {sorted(POLICY_DEFAULTS)}")
    d = POLICY_DEFAULTS[policy]
    if policy == "fifo":
        max_batch_size, max_wait_ms = 1, 0.0   # FIFO is defined by these; ignore overrides
    return BatchScheduler(
        engine,
        max_batch_size=max_batch_size if max_batch_size is not None else d["max_batch_size"],
        max_wait_ms=max_wait_ms if max_wait_ms is not None else d["max_wait_ms"],
        queue_capacity=queue_capacity,
        policy=policy,
    )
