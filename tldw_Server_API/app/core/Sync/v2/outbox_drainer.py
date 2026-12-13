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
(``core/Chat/sync_outbox_arming.py``) uses it too, with the same settings, but
starts it with :meth:`SyncOutboxRequestDrainer.start` and never waits for it.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.Utils.executor_registry import register_executor

from .outbox import SYNC_OUTBOX_WAITING_ON_HISTORY_CODES, SyncOutboxDrainResult, drain_sync_outbox

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    from .service import SyncV2Service

# An exchange skips its drain while the owner's next row waited this recently on history Sync has not applied
# (``SYNC_OUTBOX_WAITING_ON_HISTORY_CODES``): the drain would only wait again under the fence.
BLOCKED_DATASET_BACKOFF_SEC = 60.0

_claims_lock = threading.Lock()
_claimed_owners: set[str] = set()

REQUEST_DRAIN_POOL_NAME = "sync_outbox_request_drains"


class _RequestDrainPool(Executor):
    """The pool the drains a request starts (a push, a pull, a completion's reply) run on.

    The request can so stop waiting for its drain. The thread pool is built,
    and registered for the app's shutdown, at the first drain. The shutdown
    never waits for a drain, which may be queued behind a busy projection
    fence: drains not yet started are cancelled (their rows stay pending), and
    running ones finish on their own threads. A drain after a shutdown (a test
    app's lifespan, say) builds a new pool.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pool: ThreadPoolExecutor | None = None

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        with self._lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="sync-outbox-drain")
                register_executor(REQUEST_DRAIN_POOL_NAME, self)
            return self._pool.submit(fn, *args, **kwargs)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """Stop the pool without waiting and cancel what has not started, whatever the caller asks."""
        with self._lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)


_REQUEST_DRAIN_POOL = _RequestDrainPool()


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
    the log in that same exchange. It never fails the exchange (Q8):

    * An owner with nothing pending costs one indexed read, on the caller's
      thread (``peek_head``: it writes nothing and decodes no payload).
    * It is skipped while the owner's next row waited less than
      ``BLOCKED_DATASET_BACKOFF_SEC`` ago on history Sync has not applied: an
      unresolved conflict that blocks the dataset
      (``sync_projection_predecessor_unresolved``), or the unapplied history
      of the row's own object (``sync_object_history_not_applied``). A device
      exchanging every few seconds would otherwise retry it, under the fence,
      each time. The sweep still drains it, and so does the first exchange
      after the backoff.
    * Otherwise it claims the owner and drains up to ``limit`` rows on a small
      shared thread pool, in its own ChaChaNotes operation, and waits at most
      ``wait_sec`` seconds. A drain still running then (a busy projection
      fence, a slow database) finishes in the background, and the device gets
      the rows on a later pull. A drain already running for the owner in this
      process is left to finish them.
    * Waiting first matters: the device then receives the rows in this
      exchange, and a push's own envelopes are projected after them. But
      ``wait_sec`` bounds only that wait. A drain past it still holds the
      dataset's projection fence, and the push's projection queues behind it;
      on PostgreSQL for up to the fence's 10-second lock timeout, after which
      the push answers a retryable ``sync_projection_busy``.
    * A drain that fails is logged; its rows wait for the next drain. The
      reads on the caller's thread can raise; the service logs that and goes on.

    The drain after a completion's last save is :meth:`start`: the same drain,
    started without waiting.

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
        # A read only, payload undecoded: a head the drain would mark failed must not stop this exchange's drain.
        head = self.db.sync_outbox.peek_head(owner_id)
        if head is None:
            return
        if _waited_on_history_recently(head, now=datetime.now(timezone.utc)):
            logger.debug(
                "Sync outbox: owner {}'s next row {} waited on unapplied history less than {}s ago; "
                "this exchange skips the drain.",
                owner_id,
                head["seq"],
                BLOCKED_DATASET_BACKOFF_SEC,
            )
            return
        future = self._submit(service, owner_id, check_pending=False)
        if future is None:
            return
        try:
            future.result(timeout=self.wait_sec)
        except TimeoutError:
            logger.info(
                "Sync outbox: owner {} drain still runs after {}s; the exchange goes on and the rows follow later.",
                owner_id,
                self.wait_sec,
            )

    def start(self, service: SyncV2Service, *, user_id: str) -> bool:
        """Start a drain of the owner in the background and return at once; ``False`` if another drain holds the owner.

        For the reply after a completion's last save, which must not wait for a
        drain or hold a thread meanwhile. Nothing is read on the caller's
        thread: claiming the owner is an in-memory step, and the pending-row
        check runs with the drain on the pool. The claim is released when the
        drain ends, also when it fails.
        """
        return self._submit(service, str(user_id), check_pending=True) is not None

    def _submit(self, service: SyncV2Service, owner_id: str, *, check_pending: bool) -> Future[None] | None:
        if not try_claim_owner_drain(owner_id):
            logger.debug("Sync outbox: owner {} is already being drained; this drain is left to it.", owner_id)
            return None
        try:
            future = _REQUEST_DRAIN_POOL.submit(self._drain, service, owner_id, check_pending)
        except BaseException:
            release_owner_drain(owner_id)
            raise
        # A drain the app's shutdown cancels never runs, so it never releases its claim itself.
        future.add_done_callback(lambda done: release_owner_drain(owner_id) if done.cancelled() else None)
        return future

    def _drain(self, service: SyncV2Service, owner_id: str, check_pending: bool) -> None:
        try:
            with chacha_operation(independent=True):
                if check_pending and not self.db.sync_outbox.has_pending(owner_id):
                    return
                result = drain_owner_outbox(self.db, owner_id=owner_id, sync_service=service, limit=self.limit)
            logger.debug("Sync outbox: owner {} drained: {}", owner_id, result)
        except Exception as exc:  # noqa: BLE001 - Q8: a drain never fails a save or an exchange; the rows wait
            logger.bind(error_type=type(exc).__name__).warning(
                "Sync outbox: a drain failed for owner {}; the rows wait for the next drain.",
                owner_id,
            )
        finally:
            release_owner_drain(owner_id)


def _waited_on_history_recently(row: Any, *, now: datetime) -> bool:
    """Whether ``row`` (the owner's next pending outbox row) waited on unapplied history within the backoff."""
    if row["last_error_code"] not in SYNC_OUTBOX_WAITING_ON_HISTORY_CODES or not row["last_attempt_at"]:
        return False
    try:
        attempted = datetime.fromisoformat(str(row["last_attempt_at"]).replace("Z", "+00:00"))
    except ValueError:
        return False
    if attempted.tzinfo is None:
        attempted = attempted.replace(tzinfo=timezone.utc)
    return now - attempted < timedelta(seconds=BLOCKED_DATASET_BACKOFF_SEC)


__all__ = [
    "BLOCKED_DATASET_BACKOFF_SEC",
    "REQUEST_DRAIN_POOL_NAME",
    "SyncOutboxRequestDrainer",
    "drain_owner_outbox",
    "release_owner_drain",
    "try_claim_owner_drain",
]
