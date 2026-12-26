"""Prove that a newly launched ingest worker registered its own compatible vector capability."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from collections.abc import Callable
from typing import Any

# Presence counts as live for 60 seconds, so the stopped worker's last heartbeat
# cannot satisfy a check made later than that.
EARLIEST = 61
# A first start took 57 seconds on a loaded machine; allow several times that.
LATEST = 300


def replacement_ready(
    manager: Any,
    queue: str,
    deployment_id: str,
    launched: float,
    *,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Accept only presence refreshed after launch, checking at least once when started late."""
    while True:
        now = clock()
        if now >= launched + EARLIEST and manager.vector_worker_available(queue=queue, deployment_id=deployment_id):
            return True
        if not now < launched + LATEST:
            return False
        sleep(1)


async def _route() -> tuple[str, str]:
    """Load the provider policy and derive the route exactly as the standalone worker does."""
    from tldw_Server_API.app.core.AuthNZ.database import reset_db_pool
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import standalone_llm_provider_overrides
    from tldw_Server_API.app.core.workspace_vector_contract import resolve_vector_queue
    from tldw_Server_API.app.core.Workspaces.vector_policy import vector_deployment_id

    try:
        async with standalone_llm_provider_overrides():
            return resolve_vector_queue(), await asyncio.to_thread(vector_deployment_id)
    finally:
        await reset_db_pool()


def main() -> int:
    """Suppress backend output, which may describe private paths or credentials."""
    if len(sys.argv) != 2:
        print("usage: heartbeat.py <unix_timestamp_before_launch>", file=sys.stderr)
        return 2
    with os.fdopen(os.dup(1), "w") as output, open(os.devnull, "w") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
        try:
            launched = float(sys.argv[1])
            from tldw_Server_API.app.core.Jobs.manager import JobManager

            queue, deployment_id = asyncio.run(_route())
            ready = replacement_ready(JobManager(), queue, deployment_id, launched)
            print("replacement worker " + ("ready" if ready else "missing"), file=output)
            return 0 if ready else 1
        except Exception as exc:  # noqa: BLE001 - never expose database or credential-bearing errors
            print(f"heartbeat failed: {type(exc).__name__}", file=output)
            return 1


if __name__ == "__main__":
    sys.exit(main())
