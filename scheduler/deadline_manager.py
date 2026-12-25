"""Request deadlines: assign them on arrival, enforce them before execution.

Every request gets a latency budget: the client's `deadline_ms`, or the
server default. Just before a batch runs, requests whose deadline has already
passed are removed and failed with DeadlineExceeded (HTTP 504). There is no
point spending compute on an answer nobody can use. Skipping them also frees
capacity for requests that can still make it, which is what keeps goodput up
during overload.

(The spec's failure table: "Request exceeds deadline: cancel queued work or
discard late results." This implements the first option. A result that
finishes after its deadline is still returned, and the client counts it as
late; it doesn't count toward goodput.)
"""

from __future__ import annotations

from scheduler.request import InferenceRequest


class DeadlineManager:
    def __init__(self, default_deadline_ms: float = 100.0, max_deadline_ms: float = 60_000.0) -> None:
        self.default_deadline_ms = default_deadline_ms
        self.max_deadline_ms = max_deadline_ms

    def absolute_deadline(self, arrival_time: float, deadline_ms: float | None) -> float:
        """Convert a relative budget into an absolute perf_counter time."""
        budget = self.default_deadline_ms if deadline_ms is None else deadline_ms
        budget = min(budget, self.max_deadline_ms)  # cap absurd client values
        return arrival_time + budget / 1000.0

    @staticmethod
    def split_expired(requests: list[InferenceRequest], now: float):
        """Return (still_live, expired). A request is expired if `now` is past its deadline."""
        live, expired = [], []
        for r in requests:
            (expired if now > r.deadline else live).append(r)
        return live, expired
