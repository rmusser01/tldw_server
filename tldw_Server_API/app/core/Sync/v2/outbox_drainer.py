"""Drains of the Sync v2 outbox outside the request that saved the rows (#3182; sync doc §4.2).

Besides the inline drain after a save, an owner's outbox is drained by the
periodic sweep (``services/sync_outbox_drain_service.py``) and at the start of
a device's push or pull. Draining the same owner twice at once is safe (the
drain publishes by object id) but the second drain only waits on the dataset
projection fence the first one holds. So each drain in this process first
claims the owner, and a drain that finds the owner claimed leaves the rows to
the drain already running.

Every drain goes through :func:`drain_owner_outbox`, which also ends the
drain's open read on PostgreSQL (see there). The drain at a push or pull is
:class:`SyncOutboxRequestDrainer`, which the Sync service factory gives every
service it builds; the inline drain after a completion's last save
(``core/Chat/sync_outbox_arming.py``) uses it too, with the same settings.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation

from .outbox import SyncOutboxDrainResult, drain_sync_outbox

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    from .service import SyncV2Service

_claims_lock = threading.Lock()
_claimed_owners: set[str] = set()

# Drains started at a push or pull run here, so the exchange can stop waiting for one.
_REQUEST_DRAIN_THREADS = 4
_executor_lock = threading.Lock()
_executor: ThreadPoolExecutor | None = None


def try_claim_owner_drain(owner_id: str) -> bool:
    """Claim the owner for one drain in this process; ``False`` when another drain holds the claim."""
    with _claims_lock:
        if owner_id in _claimed_owners:
            return False
        _claimed_owners.add(owner_id)
        return True


def release_owner_drain(owner_id: str) -> None:
    """Release a claim taken with :func:`try_claim_owner_drain`."""
    with _claims_lock:
        _claimed_owners.discard(owner_id)


def drain_owner_outbox(
    db: CharactersRAGDB,
    *,
    owner_id: str,
    sync_service: SyncV2Service | None,
    limit: int,
) -> SyncOutboxDrainResult:
    """Run :func:`drain_sync_outbox`, then end the implicit transaction its reads leave open.

    The outbox store commits its own settle writes (delete, mark failed, count
    an attempt), also over a transaction the driver has open. But on PostgreSQL
    the drain's reads open such an implicit transaction, and a drain whose last
    step is a read (nothing pending, or a read that failed) leaves it open: on
    a thread's own connection it then sits idle in transaction, keeping its
    snapshot and its table locks, until that thread next uses the connection.
    So once the drain returns, an empty transaction commits it. That commits
    nothing a caller's explicit transaction holds, since it joins that
    transaction instead. On SQLite nothing is left open.

    The arguments and the errors are :func:`drain_sync_outbox`'s.
    """
    result = drain_sync_outbox(db, user_id=owner_id, sync_service=sync_service, limit=limit)
    if db.backend_type == BackendType.POSTGRESQL:
        with db.transaction():
            pass
    return result


class SyncOutboxRequestDrainer:
    """Drain the owner's outbox at the start of a device's push or pull: best effort and bounded.

    ``SyncV2Service.push`` and ``pull`` call it first, for the owner's default
    personal dataset only, so the device receives what the owner saved outside
    the log in that same exchange. It never fails or holds up the exchange
    (Q8):

    * An owner with nothing pending costs one indexed read, on the caller's thread.
    * Otherwise it claims the owner and drains up to ``limit`` rows on a small
      shared thread pool, in its own ChaChaNotes operation, and waits at most
      ``wait_sec`` seconds. A drain still running then (a busy projection
      fence, a slow database) finishes in the background, and the device gets
      the rows on a later pull. A drain already running for the owner in this
      process is left to finish them.
    * A drain that fails is logged; its rows wait for the next drain. The
      reads on the caller's thread can raise; the service logs that and goes on.

    Attributes:
        db: The owner's ChaChaNotes handle, the one the service's materializers use.
        limit: The most rows one drain looks at (``SYNC_V2_OUTBOX_DRAIN_BATCH``).
        wait_sec: How long the exchange waits (``SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC``).
    """

    def __init__(self, db: CharactersRAGDB, *, limit: int, wait_sec: float) -> None:
        self.db = db
        self.limit = limit
        self.wait_sec = wait_sec

    def __call__(self, service: SyncV2Service, *, user_id: str) -> None:
        owner_id = str(user_id)
        if not self.db.sync_outbox.has_pending(owner_id):
            return
        if not try_claim_owner_drain(owner_id):
            logger.debug("Sync outbox: owner {} is already being drained; this exchange does not wait.", owner_id)
            return
        try:
            future = _request_drain_executor().submit(self._drain, service, owner_id)
        except BaseException:
            release_owner_drain(owner_id)
            raise
        try:
            future.result(timeout=self.wait_sec)
        except TimeoutError:
            logger.info(
                "Sync outbox: owner {} drain still runs after {}s; the exchange goes on and the rows follow later.",
                owner_id,
                self.wait_sec,
            )

    def _drain(self, service: SyncV2Service, owner_id: str) -> None:
        try:
            with chacha_operation(independent=True):
                result = drain_owner_outbox(self.db, owner_id=owner_id, sync_service=service, limit=self.limit)
            logger.debug("Sync outbox: owner {} drained before a device exchange: {}", owner_id, result)
        except Exception as exc:  # noqa: BLE001 - Q8: a drain never fails the exchange; the rows wait
            logger.bind(error_type=type(exc).__name__).warning(
                "Sync outbox: the drain before a device exchange failed for owner {}; the rows wait for the next drain.",
                owner_id,
            )
        finally:
            release_owner_drain(owner_id)


def _request_drain_executor() -> ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=_REQUEST_DRAIN_THREADS, thread_name_prefix="sync-outbox-drain")
        return _executor


__all__ = ["SyncOutboxRequestDrainer", "drain_owner_outbox", "release_owner_drain", "try_claim_owner_drain"]
