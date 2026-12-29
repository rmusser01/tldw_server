"""Jobs delivery and catalog ownership for a source publication."""

from __future__ import annotations

import asyncio
import json
from contextlib import ExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from threading import Event

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import await_cancellation_safe_cleanup
from tldw_Server_API.app.core.Jobs.manager import JobManager

from .jobs import DOMAIN
from .service import (
    finish_source_sync_job,
    get_source_by_id,
    lock_source_state,
    record_source_result,
    set_source_attempt,
    source_attempt,
    start_source_sync_job,
)


def jobs_scope(owner: int | None):
    """Use dispatcher authority only while selecting across source owners."""
    return JobManager.scoped_rls_context(
        is_admin=owner is None,
        domain_allowlist=DOMAIN,
        owner_user_id=None if owner is None else str(owner),
    )


class LeaseLost(Exception):
    """This delivery cannot admit another business write."""


class SourceUnavailable(Exception):
    """This source no longer exists in the catalog."""


def terminal_job(jm, job_id: str) -> bool:
    """Reclaim missing, terminal, or abandoned processing reservations."""
    try:
        numeric_job_id = int(job_id)
    except (TypeError, ValueError):
        logger.warning("Reclaiming non-numeric active ingestion source job_id={!r}", job_id)
        return True
    job = jm.get_job(numeric_job_id)
    if job is None or job["status"] in {"completed", "failed", "cancelled", "quarantined"}:
        return True
    return job["status"] == "processing" and not jm.owns_live_lease(numeric_job_id, job.get("lease_id") or "")


@dataclass
class SourceAttempt:
    jm: JobManager
    jid: int
    job_uuid: str
    lease: str
    worker_id: str
    source_id: int
    lost: Event = field(default_factory=Event, init=False, repr=False)

    @contextmanager
    def guard(self):
        """Order this external commit against Jobs cancellation and lease replacement."""
        with ExitStack() as locks:
            try:
                owned = locks.enter_context(self.jm.lock_live_lease(self.jid, self.lease))
            except Exception as exc:  # Driver-specific lock timeouts revoke write admission.
                self.lost.set()
                logger.warning("Source lease admission unavailable for job {} ({})", self.jid, type(exc).__name__)
                raise LeaseLost() from exc
            if self.lost.is_set() or not owned:
                raise LeaseLost()
            yield

    @asynccontextmanager
    async def transaction(self, pool, *, claim=False, archive=False):
        """Lock catalog first, then fence the actual catalog commit with Jobs."""
        final_guard = ExitStack()
        try:
            async with pool.transaction() as db:
                state = await lock_source_state(db, self.source_id)
                record = await source_attempt(db, self.source_id, self.job_uuid)
                if not await asyncio.to_thread(self.jm.owns_live_lease, self.jid, self.lease):
                    raise LeaseLost()
                if not state:
                    raise SourceUnavailable()
                if not claim and (
                    (not archive and state.get("active_job_id") != str(self.jid))
                    or record.get("lease_id") != self.lease
                    or record.get("result_json")
                ):
                    raise LeaseLost()
                yield db, state, record
                # A second source must not block the event loop while the first
                # source awaits its catalog commit under the SQLite Jobs writer lock.
                await await_cancellation_safe_cleanup(asyncio.to_thread(final_guard.enter_context, self.guard()))
        finally:
            await await_cancellation_safe_cleanup(asyncio.to_thread(final_guard.close))

    async def claim(self, pool, *, reserve=True, disabled_error: str | None = None):
        """Return the committed result, or acquire the source for this precise delivery."""
        async with self.transaction(pool, claim=True) as (db, state, row):
            if row.get("result_json"):
                return True, json.loads(row["result_json"])
            if not reserve:
                # Archive extraction is independent. Snapshot order is rechecked under
                # the source lock at publication, allowing a newer upload to overtake.
                await set_source_attempt(db, self.source_id, self.job_uuid, self.lease)
                return True, None
            if disabled_error is not None:
                current = await get_source_by_id(db, source_id=self.source_id, for_update=True)
                if not current:
                    raise SourceUnavailable()
                if not current["enabled"]:
                    if state.get("active_job_id") == str(self.jid):
                        await finish_source_sync_job(
                            db,
                            source_id=self.source_id,
                            job_id=str(self.jid),
                            outcome="failure",
                            error=disabled_error,
                        )
                    receipt = {"status": "failed", "source_id": self.source_id, "error": disabled_error}
                    await set_source_attempt(db, self.source_id, self.job_uuid, self.lease)
                    await record_source_result(db, self.source_id, self.job_uuid, self.lease, receipt)
                    return True, receipt
            previous = state.get("active_job_id")
            if previous and previous != str(self.jid):
                if not await asyncio.to_thread(terminal_job, self.jm, previous):
                    return False, None
                await finish_source_sync_job(db, source_id=self.source_id, job_id=previous, outcome="interrupted")
            await start_source_sync_job(db, source_id=self.source_id, job_id=str(self.jid))
            await set_source_attempt(db, self.source_id, self.job_uuid, self.lease)
            return True, None

    @asynccontextmanager
    async def renewable(self, *, seconds: int, interval: float):
        """Renew while extraction awaits local or remote work. Stop promptly on revocation."""
        task = asyncio.current_task()
        self_cancelled = False
        closing = False

        async def renew():
            nonlocal self_cancelled
            try:
                while True:
                    await asyncio.sleep(interval)
                    try:
                        if await asyncio.to_thread(self.jm.renew_live_lease, self.jid, self.lease, seconds=seconds):
                            continue
                    except Exception as exc:  # noqa: BLE001 - unavailable lease storage revokes this delivery
                        logger.warning("Source lease renewal failed for job {} ({})", self.jid, type(exc).__name__)
                    self.lost.set()
                    if not closing and task is not None:
                        self_cancelled = True
                        task.cancel()
                    return
            except asyncio.CancelledError:
                return

        heartbeat = asyncio.create_task(renew())
        try:
            yield
        except asyncio.CancelledError:
            if self_cancelled:
                self_cancelled = False
                if task is None or task.uncancel() == 0:
                    raise LeaseLost() from None
            raise
        finally:
            closing = True
            heartbeat.cancel()
            try:
                await await_cancellation_safe_cleanup(heartbeat)
            except asyncio.CancelledError:
                if self_cancelled:
                    self_cancelled = False
                    if task is not None and task.uncancel() > 0:
                        raise
                else:
                    raise
            finally:
                if self_cancelled and task is not None:
                    self_cancelled = False
                    task.uncancel()
