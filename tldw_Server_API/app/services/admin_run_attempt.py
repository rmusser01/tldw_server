"""Bind administrative run transitions to the Jobs delivery that claimed them."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Coroutine
from contextlib import ExitStack
from typing import Any, Protocol, TypedDict, TypeVar

from tldw_Server_API.app.core.Jobs.manager import JobManager


class ClaimRepository(Protocol):
    """Conditional claim shared by both run stores."""

    async def mark_running(self, run_id: str, *, job_id: str, attempt_key: str) -> bool: ...


class RunOwner(TypedDict):
    """Values checked by every terminal write."""

    job_id: str
    attempt_key: str


def completed_result(
    run: dict[str, Any],
    job: dict[str, Any],
    counts: tuple[str, ...],
) -> dict[str, Any] | None:
    """Replay a committed result without consulting credentials or redoing work."""
    if run["status"] != "complete":
        return None
    if run.get("job_id") != str(job.get("id")):
        raise RuntimeError("run_job_mismatch")
    return {
        "status": "complete",
        "run_id": run["id"],
        "job_id": run["job_id"],
        **{name: run[name] for name in counts},
    }


_T = TypeVar("_T")


async def _finish_lease_io(operation: Coroutine[Any, Any, _T]) -> _T:
    """Defer repeated cancellation until the lease thread has finished."""
    worker = asyncio.create_task(operation)
    cancelled = None
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError as exc:
            cancelled = exc
    result = worker.result()
    if cancelled is not None:
        raise cancelled
    return result


async def claim_run(
    repo: ClaimRepository,
    run_id: str,
    job: dict[str, Any],
    manager: JobManager | None,
) -> RunOwner:
    """Serialize a short claim against lease changes, outside the actual work."""
    if job.get("id") is None:
        raise ValueError("missing_job_id")
    lease = str(job.get("lease_id") or "")
    owner = RunOwner(
        job_id=str(job["id"]),
        attempt_key=hashlib.sha256(lease.encode()).hexdigest() if lease else "",
    )
    stack = ExitStack()
    try:
        if lease:
            jobs = manager or JobManager()
            guard = jobs.lock_live_lease(int(job["id"]), lease)
            # Entry must register its cleanup before the finally block can run.
            owned = await _finish_lease_io(asyncio.to_thread(stack.enter_context, guard))
            if not owned:
                raise RuntimeError("run_lease_lost")
        elif manager is not None:
            raise RuntimeError("run_lease_missing")
        # Direct, unleased calls can only claim a queued run once.
        if not await repo.mark_running(run_id, **owner):
            raise RuntimeError("run_not_claimed")
        return owner
    finally:
        await _finish_lease_io(asyncio.to_thread(stack.close))
