"""End AnyIO worker threads that outlive their event loop."""
from __future__ import annotations

import threading

from anyio._backends import _asyncio


def stop_anyio_workers(timeout: float = 15) -> None:
    """Wait until the AnyIO worker threads of closed event loops have exited.

    Since AnyIO 4.17 all loops share one pool, and an idle worker lives on for 10 seconds with its
    thread-local database connection. Swap in a new pool, as AnyIO does after a fork, and stop the
    old one. Earlier versions stop a loop's workers when it closes, so there is nothing to do.
    """
    pool = getattr(_asyncio, "_threadpool", None)
    if pool is None:
        return
    _asyncio._threadpool = type(pool)()
    # shutdown() waits for busy workers without a limit, so wait for it here instead.
    stopper = threading.Thread(target=pool.shutdown, daemon=True)
    stopper.start()
    stopper.join(timeout)
