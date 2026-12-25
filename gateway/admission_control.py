"""Admission control: decide at the door whether to accept a request.

Overload policy (documented, as the spec requires):
    * If the model's queue is full, reject immediately with HTTP 429 Too Many
      Requests and a Retry-After header. A fast "no" lets a client retry
      elsewhere or back off. A slow timeout wastes everyone's time and
      keeps load high.
    * If the server is starting up or shutting down, reply 503 (handled by the API).

Why a bounded queue? Little's law: L = lambda x W. If requests arrive faster
than they are served, an unbounded queue (L) grows forever, and so does the
wait (W) for every request behind it. Capping L caps W. Roughly,
    max queueing delay ~ queue_capacity / service_rate,
so the capacity should be sized so that a full queue still drains within a
typical deadline.
"""

from __future__ import annotations

from dataclasses import dataclass

from scheduler.dynamic_batcher import BatchScheduler
from scheduler.request import InferenceRequest


@dataclass
class AdmissionDecision:
    admitted: bool
    reason: str = ""
    retry_after_s: int = 0


class AdmissionController:
    def __init__(self, scheduler: BatchScheduler, retry_after_s: int = 1) -> None:
        self.scheduler = scheduler
        self.retry_after_s = retry_after_s

    def admit(self, req: InferenceRequest) -> AdmissionDecision:
        if self.scheduler.try_enqueue(req):
            return AdmissionDecision(True)
        return AdmissionDecision(False, reason=f"queue full ({self.scheduler.queue_capacity} requests)",
                                 retry_after_s=self.retry_after_s)
