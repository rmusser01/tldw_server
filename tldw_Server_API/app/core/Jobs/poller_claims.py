"""Lease observations owned by one lifecycle job poller and its child workers."""

from __future__ import annotations

from contextlib import nullcontext
from contextvars import ContextVar
from threading import Lock
from typing import TYPE_CHECKING, Any, NamedTuple

from tldw_Server_API.app.core.DB_Management.jobs_queue_stats_repository import JobsQueueStatsRepository

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Jobs.manager import JobManager


class _Scope(NamedTuple):
    """Jobs scope from the worker at the point of acquisition."""

    is_admin: bool
    domain_allowlist: str | None
    owner_user_id: str | None


class _Claim(NamedTuple):
    """The lease identity and store that issued it, without the job payload."""

    manager: JobManager
    job_id: int
    lease_id: str
    scope: _Scope | None


class PollerClaims:
    """Capture exact claim identities across task and asyncio.to_thread boundaries.

    Lifecycle pollers process one job at a time per worker ID. Pools give each
    parallel consumer its own ID. Retain only the last claim per consumer, then
    check the database for settlement, replacement and expiry during shutdown.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._pending = 0
        self._claims: dict[str, _Claim] = {}

    def begin(self) -> None:
        """Include claims in flight across the admission gate transition."""
        with self._lock:
            self._pending += 1

    def finish(self, manager: JobManager, worker_id: str, row: dict[str, Any] | None) -> None:
        """Publish a committed lease and retire its pending marker atomically."""
        with self._lock:
            self._pending -= 1
            if row is not None:
                scope = None
                if manager.backend == "postgres":
                    scope = _Scope(
                        manager._RLS_IS_ADMIN.get(),
                        manager._RLS_DOMAIN_ALLOWLIST.get(),
                        manager._RLS_OWNER_USER_ID.get(),
                    )
                self._claims[worker_id] = _Claim(manager, int(row["id"]), str(row["lease_id"]), scope)

    def forget(self, worker_id: str) -> None:
        """Drop a claim whose worker has stopped working on it, settled or not."""
        with self._lock:
            self._claims.pop(worker_id, None)

    def snapshot(self) -> tuple[int, list[_Claim]]:
        """Copy claim identities without holding a lock across database I/O."""
        with self._lock:
            return self._pending, list(self._claims.values())


current_poller_claims: ContextVar[PollerClaims | None] = ContextVar("current_poller_claims", default=None)


def count_live_poller_claims(pollers: list[PollerClaims]) -> int:
    """Count outstanding acquisitions and live leases in one read per Jobs store and scope."""
    stores: dict[tuple[str, str, _Scope | None], tuple[JobManager, set[tuple[int, str]]]] = {}
    active = 0
    for poller in pollers:
        pending, claims = poller.snapshot()
        active += pending
        for manager, job_id, lease_id, scope in claims:
            location = manager.db_url if manager.backend == "postgres" else manager.db_path
            _, identities = stores.setdefault((manager.backend, str(location), scope), (manager, set()))
            identities.add((job_id, lease_id))
    for (_, _, scope), (manager, identities) in stores.items():
        binding = (
            manager.scoped_rls_context(
                is_admin=scope.is_admin, domain_allowlist=scope.domain_allowlist, owner_user_id=scope.owner_user_id
            )
            if scope is not None
            else nullcontext()
        )
        with binding:
            active += JobsQueueStatsRepository(manager).count_live_claims(identities)
    return active
