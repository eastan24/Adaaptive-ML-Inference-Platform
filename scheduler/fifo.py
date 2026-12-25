"""FIFO, no batching: process one request at a time, in arrival order.

This is the Step 1 baseline, now running through the same scheduler code as
the batching policies. That way a comparison isolates the batching decision,
not differences in plumbing.
"""

from scheduler.dynamic_batcher import BatchScheduler


def FifoScheduler(engine, *, queue_capacity: int) -> BatchScheduler:
    return BatchScheduler(engine, max_batch_size=1, max_wait_ms=0.0,
                          queue_capacity=queue_capacity, policy="fifo")
