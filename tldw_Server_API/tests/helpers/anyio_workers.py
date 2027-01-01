"""End AnyIO worker threads that outlive their event loop."""
from __future__ import annotations

from anyio._backends import _asyncio


def stop_anyio_workers(timeout: float = 15) -> None:
    """Stop AnyIO's idle worker threads and wait for them.

    Call it before ``close_all_connections()``, which leaves a live thread's connection open.

    Since AnyIO 4.17 all event loops share one pool, whose idle workers live on for 10 seconds.
    Earlier versions tell a loop's workers to stop when it closes, without waiting for them, and
    this does nothing. AnyIO has no public call for it: if a later version renames these private
    names, tests that delete a database right after use fail again.
    """
    pool = getattr(_asyncio, "_threadpool", None)
    if pool is None:
        return
    with pool.lock:
        idle = list(pool.idle_workers)
        pool.idle_workers.clear()  # so that no other event loop hands them work
        for worker in idle:
            worker.queue.put_nowait(None)
    for worker in idle:
        worker.join(timeout)
        assert not worker.is_alive(), f"{worker.name} did not stop"
