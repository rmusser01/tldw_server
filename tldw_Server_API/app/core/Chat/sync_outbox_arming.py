"""Arming global Chat writes for the Sync v2 outbox (#3182, Waves 12 through 12c).

Non-completion writers check the chat's global scope, then call
``arm_owner_save`` or ``arm_owner_save_blocking`` before opening the transaction.
They pass the result explicitly to the writer and, after commit, to
``start_owner_drain``. Only completions set the request context below.

``POST /chat/completions`` with ``save_to_db`` writes
the chat and its messages itself, with no Sync envelope. For an owner with an
active Sync v2 profile, each of those writes also records its object in the
ChaChaNotes outbox (``db.sync_outbox``) in the row's own transaction, so the row
and its outbox row commit or roll back together. The drain (Sync v2
``outbox.py``) publishes them later (sync doc section 4.2).

Completion preparation decides once per request, before the first write,
whether the save is armed, and sets :data:`current_sync_outbox_arming` to the
result (``None`` when it is not). The writers read it:

- ``_save_message_turn_to_db`` in the chat endpoint, for every message row
  (system, user, assistant, tool and tool-loop replies, streamed or not);
- Selected history admission and settlement, for the input chain and each result;
- ``history_context``, for the conversation create (passed explicitly to
  ``chat_helpers.get_or_create_conversation``) and the retry instruction block.

A conversation the save creates is enqueued in the transaction that creates
it. A conversation the save finds is noted on the request's arming
(:func:`record_existing_conversation`), and enqueued in each of the save's
message transactions into it, ahead of the messages: it may never have been
published (it was saved before the profile, or by a writer outside Sync), and
devices would otherwise receive messages for a chat they never had. An enqueue
of an object with a row does nothing, so the chat keeps the row, and the
sequence, of its first enqueue, and a message transaction that rolled back
cannot leave the next one without its chat. The chat's row is bookkeeping: it
is written under a savepoint, and when it cannot be written the messages' rows
still are. The drain drops it when Sync already has it, and withholds it when
another dataset holds it.

A save is armed when it persists, is in the global scope (workspace chats are
never routed to Sync), is neither a saved-media analysis nor a selected
durable turn, and its owner has an active Sync v2 profile whose default
dataset can take chats: not client-private, with ``chat.conversation`` and
``chat.message`` enrolled. Rows such a dataset refuses could only be marked
failed, so they are never written.

The profile lookup is bounded (``PROFILE_LOOKUP_TIMEOUT_SEC``), and runs on
threads of its own, never the default executor's. A lookup that
failed for now (past that bound, a store or database that did not answer, busy
contention) arms the save anyway, so a lookup error never loses a publication:
the sweep looks the owner up again and publishes the rows. A lookup that can
never succeed (a refused Sync storage configuration, a wiring or permission
error) does not arm: every later lookup, the sweep's too, would fail the same
way, and the rows would pile up undrained. Nothing here writes to Sync, so Sync
can never fail the save (decision 20, Q8).

A workspace-scoped save is not armed, but it may not write to its workspace
chat: when that chat's assistant does not match, ``get_or_create_conversation``
forks it into a new global chat. For that case the arming leaves
:data:`current_sync_outbox_fork_arming`, which the fork awaits before it
creates the chat. It looks the owner's profile up then, as for a global save,
and arms the rest of the request; a save that does not fork never looks it up.

Every completion sets both variables before its first write, so a
value can never carry into another request's saves, even where a caller runs
the app in its own task (an in-process ASGI transport).

After the request's last save, :func:`drain_after_completion_save` starts
publishing the owner's pending rows (the non-stream reply and the tool loop, or
the stream finalizer), so another device sees the turn on its next pull. It is
the drain a device's push or pull starts (``SyncOutboxRequestDrainer`` in Sync
v2 ``outbox_drainer.py``), with the same settings: it claims the owner in this
process and drains at most ``SYNC_V2_OUTBOX_DRAIN_BATCH`` rows. But the reply
never waits for it: the drain runs on the drainer's own pool, and the reply,
its tool results and the stream's ``[DONE]`` go out at once. The drain releases
the owner when it ends. An owner another drain holds is left to that drain.
Nothing it raises reaches the reply. Rows it leaves (a blocked dataset, a busy
fence, a failed provider call that never reached it) stay pending for the
device's next push or pull and the periodic sweep.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import sqlite3
import threading
from collections.abc import Awaitable, Callable, Iterable
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.config_sections.sync_outbox import load_sync_outbox_drain_config
from tldw_Server_API.app.core.DB_Management.backends.base import (
    AuthorizationDeniedError,
    ConstraintViolationError,
    NotSupportedError,
)
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.retry_policy import is_retryable_contention
from tldw_Server_API.app.core.Sync_Contracts.errors import SyncStoreConfigurationError, SyncStoreError
from tldw_Server_API.app.core.Utils.executor_registry import register_executor

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Sync.v2.models import SyncDomain
    from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service

# How long a completion waits for its owner's Sync profile lookup; past it, the lookup counts as failed for now.
PROFILE_LOOKUP_TIMEOUT_SEC = 2.0
# The profile lookups' own threads (``_PROFILE_LOOKUP_POOL``), registered for the app's shutdown under this name.
PROFILE_LOOKUP_THREADS = 4
PROFILE_LOOKUP_POOL_NAME = "sync_outbox_profile_lookups"
# What an armed save enqueues; the owner's default dataset must be able to take both.
_ARMED_DOMAINS: tuple[SyncDomain, ...] = ("chat.conversation", "chat.message")
# Lookup failures that may clear by themselves: a timeout, a lost connection, a store or database that did not answer.
_TRANSIENT_LOOKUP_ERRORS: tuple[type[BaseException], ...] = (
    TimeoutError,
    asyncio.TimeoutError,
    FutureTimeoutError,
    ConnectionError,
    sqlite3.OperationalError,
    BackendDatabaseError,
    SyncStoreError,
)
# ...except these, which fail the same way every time until someone changes something.
_PERMANENT_LOOKUP_ERRORS: tuple[type[BaseException], ...] = (
    SyncStoreConfigurationError,
    AuthorizationDeniedError,
    ConstraintViolationError,
    NotSupportedError,
)


class _ProfileLookupPool(Executor):
    """The threads the profile lookups run on, built and registered for the app's shutdown at the first lookup.

    A lookup past its bound keeps running until it returns, and keeps its
    thread: on the default executor that would be a thread the message saves
    need, one more for every slow lookup. Here at most
    ``PROFILE_LOOKUP_THREADS`` lookups hold threads; one queued behind them
    times out at its bound like one that runs, and is cancelled before it
    starts. The shutdown never waits for a lookup, and a lookup after it builds
    a new pool. A known limit: should all of its threads hang for good, every
    completion's lookup times out, and their rows wait for the sweep until the
    process restarts.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pool: ThreadPoolExecutor | None = None

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        with self._lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(
                    max_workers=PROFILE_LOOKUP_THREADS, thread_name_prefix="sync-outbox-profile-lookup"
                )
                register_executor(PROFILE_LOOKUP_POOL_NAME, self)
            return self._pool.submit(fn, *args, **kwargs)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """Stop the pool without waiting and cancel the lookups that have not started, whatever the caller asks."""
        with self._lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)


_PROFILE_LOOKUP_POOL = _ProfileLookupPool()


@dataclass(frozen=True)
class SyncOutboxArming:
    """The owner whose saves this request records in the Sync v2 outbox.

    ``sync_service`` is the owner's active Sync v2 service as the arming lookup
    found it, for the inline drain, or ``None`` when the lookup failed: then the
    rows are enqueued but not drained inline, since a drain without a service
    drops them.
    """

    owner_id: str
    sync_service: Any = field(default=None, compare=False, repr=False)
    # The chats this request writes into but did not create (record_existing_conversation).
    found_conversations: set[str] = field(default_factory=set, compare=False, repr=False)

    def enqueue_conversation(self, db: Any, conn: Any, conversation_id: str) -> None:
        """Record a chat this save created, in the transaction ``conn`` that created it."""
        db.sync_outbox.enqueue(conn, owner_id=self.owner_id, domain="chat.conversation", object_id=conversation_id)

    def enqueue_update(self, db: Any, conn: Any, domain: str, object_id: str) -> None:
        """Record an update in the writer's transaction without enrolling a previously unpublished object."""
        db.sync_outbox.enqueue(conn, owner_id=self.owner_id, domain=domain, object_id=object_id, kind="update")

    def enqueue_messages(self, db: Any, conn: Any, conversation_id: str, message_ids: Iterable[str]) -> None:
        """Record saved messages of ``conversation_id``, in the transaction ``conn`` that saved them.

        A chat the request found goes in first, under a savepoint of that
        transaction (``_enqueue_found_conversation``).
        """
        message_ids = list(message_ids)
        if message_ids and conversation_id in self.found_conversations:
            self._enqueue_found_conversation(db, conn, conversation_id)
        for message_id in message_ids:
            db.sync_outbox.enqueue(
                conn,
                owner_id=self.owner_id,
                domain="chat.message",
                object_id=message_id,
                conversation_id=conversation_id,
            )

    def _enqueue_found_conversation(self, db: Any, conn: Any, conversation_id: str) -> None:
        """Enqueue a found chat in the caller's open transaction ``conn``; when it cannot be, roll it back alone.

        The save then goes on, unless the failure ended the caller's
        transaction: SQLite rolls a whole transaction back by itself on a full
        disk or an I/O error, and the message's own outbox row would then be
        written outside it, with nothing to roll it back with its message. On
        PostgreSQL an error never ends the transaction: one the savepoint could
        not recover stays aborted, and the message's enqueue fails with it.
        """
        try:
            with db.savepoint_transaction() as savepoint:
                self.enqueue_conversation(db, savepoint, conversation_id)
        except Exception as exc:  # noqa: BLE001 - the outbox row never fails the save (decision 20)
            if not getattr(conn, "in_transaction", True):
                raise
            logger.warning(
                "Sync outbox: chat {} of owner {} could not be recorded ({}); its new messages still are.",
                conversation_id,
                self.owner_id,
                type(exc).__name__,
            )


current_sync_outbox_arming: ContextVar[SyncOutboxArming | None] = ContextVar("sync_outbox_arming", default=None)
# For a workspace-scoped save: arms the request when it forks its workspace chat into a new global chat.
current_sync_outbox_fork_arming: ContextVar[Callable[[], Awaitable[SyncOutboxArming | None]] | None] = ContextVar(
    "sync_outbox_fork_arming", default=None
)


async def record_existing_conversation(db: Any, conversation_id: str | None, *, created: bool, persists: bool) -> None:
    """Note the chat an armed save writes into but did not create; its message transactions enqueue it first.

    Nothing is written here: the chat's row goes into the transaction of each
    message saved into it (``SyncOutboxArming.enqueue_messages``), so it takes
    a lower outbox sequence than those messages, and the drain publishes the
    chat first.
    """
    arming = current_sync_outbox_arming.get()
    if arming is None or db is None or not conversation_id or created or not persists:
        return
    arming.found_conversations.add(conversation_id)


async def arm_completion_save(
    *,
    owner_id: str | None,
    persists: bool,
    scope_type: str,
    media_analysis: bool,
    selected_durable: bool,
    lookup_active_profile: Callable[[], SyncV2Service | None],
    tenant_id: str | None = None,
    lookup_timeout_sec: float = PROFILE_LOOKUP_TIMEOUT_SEC,
    lookup_global_profile: Callable[[], SyncV2Service | None] | None = None,
) -> SyncOutboxArming | None:
    """Decide whether this completion's saves are recorded in the outbox, and set it for the request.

    For a workspace-scoped save, ``lookup_global_profile`` is the owner's
    global-scope lookup. Nothing is looked up now; the request's fork arming
    (:data:`current_sync_outbox_fork_arming`) runs it if the save forks its
    workspace chat into a new global chat.

    ``lookup_active_profile`` returns the owner's active Sync v2 service, or
    ``None``. It runs only for a save that could be armed, on the lookups' own
    threads (``_ProfileLookupPool``), with the check that the owner's default
    dataset can take chats, and the completion waits for both at most
    ``lookup_timeout_sec``, a wait for a free thread included.

    ``tenant_id`` is the ``client_id`` of the database the save writes to. On
    PostgreSQL it is the row-level security tenant, and an outbox row for any
    other owner fails the policy and rolls the saved row back with it. The
    per-user database is always bound to its user, so a mismatch is a wiring
    fault: the save goes ahead unarmed, as before the outbox (decision 20).
    """
    arming: SyncOutboxArming | None = None
    eligible = bool(persists and owner_id and not media_analysis and not selected_durable)
    current_sync_outbox_fork_arming.set(
        functools.partial(
            arm_completion_save,
            owner_id=owner_id,
            persists=True,
            scope_type="global",
            media_analysis=False,
            selected_durable=False,
            lookup_active_profile=lookup_global_profile,
            tenant_id=tenant_id,
            lookup_timeout_sec=lookup_timeout_sec,
        )
        if eligible and scope_type == "workspace" and lookup_global_profile is not None
        else None
    )
    if eligible and owner_id and scope_type != "workspace" and _matches_tenant(owner_id, tenant_id):
        arming = await _arm_save(owner_id, lookup_active_profile, lookup_timeout_sec)
    current_sync_outbox_arming.set(arming)
    return arming


def _matches_tenant(owner_id: str, tenant_id: str | None) -> bool:
    """A known tenant mismatch would roll back the writer's transaction under RLS."""
    if tenant_id is not None and str(tenant_id) != owner_id:
        logger.warning("Sync outbox: the save's database belongs to another tenant; not recording the save.")
        return False
    return True


def _owner_database(db: Any, owner_id: str) -> bool:
    """Require the owner's ChaCha handle, checking both the trusted owner and the session tenant."""
    tenant_id = getattr(db, "client_id", None)
    return bool(
        owner_id
        and owner_id.strip()
        and tenant_id is not None
        and _matches_tenant(owner_id, tenant_id)
        and str(getattr(db, "owner_user_id", tenant_id)) == owner_id
    )


def _active_chat_profile(owner_id: str) -> SyncV2Service | None:
    """Use the same Chat product selection as routed messages, without importing the API layer."""
    from tldw_Server_API.app.core.Sync.v2.server_origin import get_active_chat_server_origin_sync_service_for_user

    return get_active_chat_server_origin_sync_service_for_user(owner_id)


async def arm_owner_save(db: Any, owner_id: str) -> SyncOutboxArming | None:
    """Arm an explicit global Chat writer before its transaction, leaving completion context untouched."""
    if not _owner_database(db, owner_id):
        return None
    return await _arm_save(owner_id, functools.partial(_active_chat_profile, owner_id), PROFILE_LOOKUP_TIMEOUT_SEC)


def arm_owner_save_blocking(db: Any, owner_id: str) -> SyncOutboxArming | None:
    """Arm a global Chat writer on a worker thread, including queue time in the lookup bound."""
    if not _owner_database(db, owner_id):
        return None
    try:
        future = _submit_lookup(owner_id, functools.partial(_active_chat_profile, owner_id))
        try:
            return future.result(timeout=PROFILE_LOOKUP_TIMEOUT_SEC)
        except FutureTimeoutError:
            future.cancel()  # Don't start a queued lookup after the writer has moved on.
            raise
    except Exception as exc:  # noqa: BLE001 - classified below; a lookup never fails the save
        return _failed_lookup(exc, owner_id)


async def _arm_save(
    owner_id: str, lookup_active_profile: Callable[[], SyncV2Service | None], timeout: float
) -> SyncOutboxArming | None:
    """Await the lookup without blocking the event loop or using its default executor."""
    try:
        future = _submit_lookup(owner_id, lookup_active_profile)
        return await asyncio.wait_for(asyncio.wrap_future(future), timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - classified below; a lookup never fails the save
        return _failed_lookup(exc, owner_id)


def _submit_lookup(
    owner_id: str, lookup_active_profile: Callable[[], SyncV2Service | None]
) -> Future[SyncOutboxArming | None]:
    """Keep the profile lookup and dataset checks together on the bounded pool."""
    return _PROFILE_LOOKUP_POOL.submit(
        contextvars.copy_context().run, _publishable_profile, lookup_active_profile, owner_id
    )


def _publishable_profile(lookup_active_profile: Callable[[], SyncV2Service | None], owner_id: str) -> SyncOutboxArming | None:
    """Arm only when the owner's active default dataset can take the chats a save enqueues."""
    from tldw_Server_API.app.core.Sync.v2.server_origin import (  # Sync loads only for a save that could be armed
        applied_capture_refusal,
        find_default_personal_dataset,
    )

    service = lookup_active_profile()
    if service is None:
        return None
    dataset = find_default_personal_dataset(service, owner_id)
    if dataset is None:
        return None
    for domain in _ARMED_DOMAINS:
        refusal = applied_capture_refusal(service, dataset, domain)
        if refusal is not None:
            logger.debug(
                "Sync outbox: owner {}'s saves are not recorded; their dataset refuses {} ({}).",
                owner_id,
                domain,
                refusal,
            )
            return None
    return SyncOutboxArming(owner_id, sync_service=service)


def _failed_lookup(exc: BaseException, owner_id: str) -> SyncOutboxArming | None:
    """Arm for the sweep only when the lookup failure may clear by itself."""
    transient = isinstance(exc, _TRANSIENT_LOOKUP_ERRORS) or is_retryable_contention(exc)
    if transient and not isinstance(exc, _PERMANENT_LOOKUP_ERRORS):
        logger.warning(
            "Sync v2 profile lookup failed for now for owner {}'s save ({}); its rows are enqueued "
            "for the sweep to publish.",
            owner_id,
            type(exc).__name__,
        )
        return SyncOutboxArming(owner_id)
    logger.warning(
        "Sync v2 profile lookup failed for owner {}'s save ({}), and would fail again; its rows are "
        "not recorded in the Sync outbox.",
        owner_id,
        type(exc).__name__,
    )
    return None


async def drain_after_completion_save(db: Any) -> None:
    """Start publishing the request's outbox rows after its last save, and return at once.

    Best effort and never failing the reply (decision 20). The drain runs on
    the request drainer's own pool, in an independent ChaCha operation (the
    request's operation shares one connection between its threads, and a drain
    left running must not use it), with its pending-row check. So the reply
    neither waits for the drain nor holds a thread of the default executor,
    which the message saves use, while it runs.

    Nothing is drained when the request is not armed, its profile lookup
    failed (a drain given no service would drop the rows), the owner has
    nothing pending, or another drain in this process holds the owner.
    """
    start_owner_drain(db, current_sync_outbox_arming.get())


def start_owner_drain(db: Any, arming: SyncOutboxArming | None) -> None:
    """After commit, start the owner's background drain only if the lookup returned a service."""
    if arming is None or arming.sync_service is None or db is None:
        return
    try:
        from tldw_Server_API.app.core.Sync.v2.outbox_drainer import SyncOutboxRequestDrainer  # loads only when armed

        config = load_sync_outbox_drain_config()
        drainer = SyncOutboxRequestDrainer(db, limit=config.batch_size, wait_sec=config.request_wait_sec)
        drainer.start(arming.sync_service, user_id=arming.owner_id)
    except Exception as exc:  # noqa: BLE001 - Sync never fails the reply (decision 20)
        logger.warning(
            "Sync outbox: the inline drain for owner {} could not start ({}).", arming.owner_id, type(exc).__name__
        )
