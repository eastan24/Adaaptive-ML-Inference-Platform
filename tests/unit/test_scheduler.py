"""Scheduler behavior tests, using a fake engine so they're fast and deterministic.

The fake engine returns each input's own value as its output. That lets us
check that every request gets back *its own* row, not a neighbor's.
"""

import asyncio
import time

import pytest
import torch

from runtime.torch_engine import BatchResult
from scheduler.deadline_manager import DeadlineManager
from scheduler.dynamic_batcher import BatchScheduler, build_scheduler
from scheduler.request import DeadlineExceeded, InferenceRequest


class FakeEngine:
    def __init__(self, delay_s: float = 0.0, fail: bool = False):
        self.delay_s, self.fail = delay_s, fail
        self.batch_sizes: list[int] = []

    def predict(self, batch: torch.Tensor) -> BatchResult:
        self.batch_sizes.append(batch.shape[0])
        if self.delay_s:
            time.sleep(self.delay_s)       # runs on the execution thread, like real compute
        if self.fail:
            raise RuntimeError("boom")
        ids = batch.view(batch.shape[0], -1)[:, 0]          # each input's id
        probs = torch.stack([ids, -ids], dim=1)             # row i depends only on input i
        return BatchResult(probabilities=probs, labels=ids.long(), execution_ms=1.0)


def make_request(i: int, deadline_s: float = 10.0) -> InferenceRequest:
    now = time.perf_counter()
    return InferenceRequest(
        request_id=str(i), model_name="cnn", model_version="test", arrival_time=now,
        deadline=now + deadline_s, input_data=torch.full((1, 2, 2), float(i)),
        future=asyncio.get_running_loop().create_future(),
    )


def run(coro):
    return asyncio.run(coro)


def test_fifo_runs_one_request_per_batch():
    async def main():
        eng = FakeEngine()
        s = build_scheduler("fifo", eng, queue_capacity=64)
        s.start()
        reqs = [make_request(i) for i in range(10)]
        for r in reqs:
            assert s.try_enqueue(r)
        results = await asyncio.gather(*(r.future for r in reqs))
        await s.stop()
        assert eng.batch_sizes == [1] * 10
        assert all(res.batch_size == 1 for res in results)
    run(main())


def test_dynamic_dispatches_as_soon_as_batch_is_full():
    async def main():
        eng = FakeEngine()
        # A huge wait: if 8 requests dispatch quickly, it's because the batch filled.
        s = BatchScheduler(eng, max_batch_size=8, max_wait_ms=10_000, queue_capacity=64)
        s.start()
        reqs = [make_request(i) for i in range(8)]
        for r in reqs:
            s.try_enqueue(r)
        t0 = time.perf_counter()
        await asyncio.wait_for(asyncio.gather(*(r.future for r in reqs)), timeout=1.0)
        assert time.perf_counter() - t0 < 0.5
        await s.stop()
        assert eng.batch_sizes == [8]
    run(main())


def test_dynamic_dispatches_partial_batch_after_max_wait():
    async def main():
        eng = FakeEngine()
        s = BatchScheduler(eng, max_batch_size=32, max_wait_ms=30, queue_capacity=64)
        s.start()
        reqs = [make_request(i) for i in range(3)]   # far fewer than 32
        t0 = time.perf_counter()
        for r in reqs:
            s.try_enqueue(r)
        await asyncio.gather(*(r.future for r in reqs))
        waited = time.perf_counter() - t0
        await s.stop()
        assert eng.batch_sizes == [3]
        assert 0.025 <= waited < 0.5, waited   # it waited about max_wait, not forever
    run(main())


def test_each_request_gets_its_own_row():
    async def main():
        s = BatchScheduler(FakeEngine(), max_batch_size=16, max_wait_ms=5, queue_capacity=64)
        s.start()
        reqs = [make_request(i) for i in range(40)]
        for r in reqs:
            s.try_enqueue(r)
        results = await asyncio.gather(*(r.future for r in reqs))
        await s.stop()
        for i, res in enumerate(results):
            assert res.label == i
            assert res.probabilities.tolist() == [float(i), -float(i)]
    run(main())


def test_requests_queue_behind_a_running_batch_and_form_the_next_batch():
    async def main():
        eng = FakeEngine(delay_s=0.05)
        s = BatchScheduler(eng, max_batch_size=16, max_wait_ms=0, queue_capacity=64)
        s.start()
        first = make_request(0)
        s.try_enqueue(first)
        await asyncio.sleep(0.01)                 # first batch (size 1) is now executing
        rest = [make_request(i) for i in range(1, 11)]
        for r in rest:
            s.try_enqueue(r)
        await asyncio.gather(first.future, *(r.future for r in rest))
        await s.stop()
        # With zero wait, batching still happens under load: the 10 that queued
        # during execution run together.
        assert eng.batch_sizes == [1, 10]
    run(main())


def test_expired_requests_are_dropped_before_execution():
    async def main():
        eng = FakeEngine(delay_s=0.05)
        s = BatchScheduler(eng, max_batch_size=1, max_wait_ms=0, queue_capacity=64)
        s.start()
        blocker = make_request(0)
        doomed = make_request(1, deadline_s=0.01)   # will expire while waiting behind blocker
        s.try_enqueue(blocker)
        s.try_enqueue(doomed)
        await blocker.future
        with pytest.raises(DeadlineExceeded):
            await doomed.future
        await s.stop()
        assert eng.batch_sizes == [1]            # the doomed request never ran
        assert s.stats["expired"] == 1
    run(main())


def test_engine_failure_fails_the_whole_batch_instead_of_hanging():
    async def main():
        s = BatchScheduler(FakeEngine(fail=True), max_batch_size=4, max_wait_ms=5, queue_capacity=64)
        s.start()
        reqs = [make_request(i) for i in range(4)]
        for r in reqs:
            s.try_enqueue(r)
        outcomes = await asyncio.wait_for(
            asyncio.gather(*(r.future for r in reqs), return_exceptions=True), timeout=1.0)
        await s.stop()
        assert all(isinstance(o, RuntimeError) for o in outcomes)
    run(main())


def test_full_queue_rejects_new_requests():
    async def main():
        s = BatchScheduler(FakeEngine(), max_batch_size=1, max_wait_ms=0, queue_capacity=3)
        # Accept requests but don't start the loop, so nothing drains the queue.
        s._accepting = True
        accepted = [s.try_enqueue(make_request(i)) for i in range(5)]
        assert accepted == [True, True, True, False, False]
        assert s.stats["rejected"] == 2
    run(main())


def test_shutdown_drains_queued_work():
    async def main():
        eng = FakeEngine(delay_s=0.01)
        s = BatchScheduler(eng, max_batch_size=4, max_wait_ms=0, queue_capacity=64)
        s.start()
        reqs = [make_request(i) for i in range(12)]
        for r in reqs:
            s.try_enqueue(r)
        await s.stop(drain_timeout_s=2.0)
        assert all(r.future.done() and not r.future.cancelled() and r.future.exception() is None
                   for r in reqs)
        assert not s.try_enqueue(make_request(99))   # no new work after stop
    run(main())


def test_deadline_manager_uses_default_and_caps_budget():
    dm = DeadlineManager(default_deadline_ms=100, max_deadline_ms=1000)
    assert dm.absolute_deadline(10.0, None) == pytest.approx(10.1)
    assert dm.absolute_deadline(10.0, 50) == pytest.approx(10.05)
    assert dm.absolute_deadline(10.0, 10_000_000) == pytest.approx(11.0)
