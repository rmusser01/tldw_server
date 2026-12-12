"""Bind administrative run transitions to the Jobs delivery that claimed them."""

from __future__ import annotations

import asyncio
import hashlib
from contextlib import ExitStack
from typing import Any, Protocol, TypedDict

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
            entering = asyncio.create_task(asyncio.to_thread(stack.enter_context, guard))
            try:
                owned = await asyncio.shield(entering)
            except asyncio.CancelledError:
                # The thread may still acquire the lock. Let it register cleanup first.
                await entering
                raise
            if not owned:
                raise RuntimeError("run_lease_lost")
        elif manager is not None:
            raise RuntimeError("run_lease_missing")
        # Direct, unleased calls can only claim a queued run once.
        if not await repo.mark_running(run_id, **owner):
            raise RuntimeError("run_not_claimed")
        return owner
    finally:
        await asyncio.to_thread(stack.close)
