"""Arming the unversioned completion save for the Sync v2 outbox (#3182, Wave 12).

``POST /chat/completions`` with ``save_to_db`` and no history selection writes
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
- ``history_context``, for the conversation create (passed explicitly to
  ``chat_helpers.get_or_create_conversation``) and the retry instruction block.

A conversation the save creates is enqueued in the transaction that creates
it. A conversation the save finds is enqueued once per request, in a
transaction of its own, before the save's first message
(:func:`record_existing_conversation`): it may never have been published (it
was saved before the profile, or by a writer outside Sync), and devices would
otherwise receive messages for a chat they never had. The drain drops it when
Sync already has it, and withholds it when another dataset holds it.

A save is armed when it persists, is in the global scope (workspace chats are
never routed to Sync), is neither a saved-media analysis nor a versioned
history turn, and its owner has an active Sync v2 profile whose default
dataset can take chats: not client-private, with ``chat.conversation`` and
``chat.message`` enrolled. Rows such a dataset refuses could only be marked
failed, so they are never written.

The profile lookup is bounded (``PROFILE_LOOKUP_TIMEOUT_SEC``). A lookup that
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

Every unversioned completion sets both variables before its first write, so a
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
import functools
import sqlite3
from collections.abc import Awaitable, Callable, Iterable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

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

# How long a completion waits for its owner's Sync profile lookup; past it, the lookup counts as failed for now.
PROFILE_LOOKUP_TIMEOUT_SEC = 2.0
# What an armed save enqueues; the owner's default dataset must be able to take both.
_ARMED_DOMAINS = ("chat.conversation", "chat.message")
# Lookup failures that may clear by themselves: a timeout, a lost connection, a store or database that did not answer.
_TRANSIENT_LOOKUP_ERRORS: tuple[type[BaseException], ...] = (
    TimeoutError,
    asyncio.TimeoutError,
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

    def enqueue_conversation(self, db: Any, conn: Any, conversation_id: str) -> None:
        """Record a chat this save created, in the transaction ``conn`` that created it."""
        db.sync_outbox.enqueue(conn, owner_id=self.owner_id, domain="chat.conversation", object_id=conversation_id)

    def enqueue_messages(self, db: Any, conn: Any, conversation_id: str, message_ids: Iterable[str]) -> None:
        """Record saved messages of ``conversation_id``, in the transaction ``conn`` that saved them."""
        for message_id in message_ids:
            db.sync_outbox.enqueue(
                conn,
                owner_id=self.owner_id,
                domain="chat.message",
                object_id=message_id,
                conversation_id=conversation_id,
            )


current_sync_outbox_arming: ContextVar[SyncOutboxArming | None] = ContextVar("sync_outbox_arming", default=None)
# For a workspace-scoped save: arms the request when it forks its workspace chat into a new global chat.
current_sync_outbox_fork_arming: ContextVar[Callable[[], Awaitable[SyncOutboxArming | None]] | None] = ContextVar(
    "sync_outbox_fork_arming", default=None
)


async def record_existing_conversation(db: Any, conversation_id: str | None, *, created: bool, persists: bool) -> None:
    """Enqueue the chat an armed save writes into but did not create; once per request, before its first message.

    The row has a transaction of its own, so it takes a lower outbox sequence
    than the messages saved after it, and the drain publishes the chat first.
    It is idempotent: a chat with a pending row keeps that row. Bookkeeping
    only: when it cannot be written, the save goes on and its messages are
    still enqueued.
    """
    arming = current_sync_outbox_arming.get()
    if arming is None or db is None or not conversation_id or created or not persists:
        return

    def record() -> None:
        with db.transaction() as conn:
            arming.enqueue_conversation(db, conn, conversation_id)

    try:
        await asyncio.to_thread(record)
    except Exception as exc:  # noqa: BLE001 - the outbox row never fails the save (decision 20)
        logger.warning(
            "Sync outbox: chat {} of owner {} could not be recorded ({}); its new messages still are.",
            conversation_id,
            arming.owner_id,
            type(exc).__name__,
        )


async def arm_completion_save(
    *,
    owner_id: str | None,
    persists: bool,
    scope_type: str,
    media_analysis: bool,
    versioned: bool,
    lookup_active_profile: Callable[[], object | None],
    tenant_id: str | None = None,
    lookup_timeout_sec: float = PROFILE_LOOKUP_TIMEOUT_SEC,
    lookup_global_profile: Callable[[], object | None] | None = None,
) -> SyncOutboxArming | None:
    """Decide whether this completion's saves are recorded in the outbox, and set it for the request.

    For a workspace-scoped save, ``lookup_global_profile`` is the owner's
    global-scope lookup. Nothing is looked up now; the request's fork arming
    (:data:`current_sync_outbox_fork_arming`) runs it if the save forks its
    workspace chat into a new global chat.

    ``lookup_active_profile`` returns the owner's active Sync v2 service, or
    ``None``. It runs only for a save that could be armed, off the event loop,
    with the check that the owner's default dataset can take chats, and the
    completion waits for both at most ``lookup_timeout_sec``.

    ``tenant_id`` is the ``client_id`` of the database the save writes to. On
    PostgreSQL it is the row-level security tenant, and an outbox row for any
    other owner fails the policy and rolls the saved row back with it. The
    per-user database is always bound to its user, so a mismatch is a wiring
    fault: the save goes ahead unarmed, as before the outbox (decision 20).
    """
    arming: SyncOutboxArming | None = None
    eligible = bool(persists and owner_id and not media_analysis and not versioned)
    current_sync_outbox_fork_arming.set(
        functools.partial(
            arm_completion_save,
            owner_id=owner_id,
            persists=True,
            scope_type="global",
            media_analysis=False,
            versioned=False,
            lookup_active_profile=lookup_global_profile,
            tenant_id=tenant_id,
            lookup_timeout_sec=lookup_timeout_sec,
        )
        if eligible and scope_type == "workspace" and lookup_global_profile is not None
        else None
    )
    if eligible and owner_id and scope_type != "workspace":
        if tenant_id is not None and str(tenant_id) != owner_id:
            logger.warning(
                "A completion save's database is bound to another tenant than its owner; it is not recorded in "
                "the Sync outbox."
            )
            current_sync_outbox_arming.set(None)
            return None
        service: object | None = None
        try:
            service = await asyncio.wait_for(
                asyncio.to_thread(_publishable_profile, lookup_active_profile, owner_id), timeout=lookup_timeout_sec
            )
            active = service is not None
        except Exception as exc:  # noqa: BLE001 - classified below; a lookup never fails the save
            active = _lookup_failure_arms(exc, owner_id)
        if active:
            arming = SyncOutboxArming(owner_id, sync_service=service)
    current_sync_outbox_arming.set(arming)
    return arming


def _publishable_profile(lookup_active_profile: Callable[[], object | None], owner_id: str) -> object | None:
    """Return the owner's active Sync service when its default dataset can take the chats a save enqueues."""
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
                "Sync outbox: owner {}'s completion saves are not recorded; their dataset refuses {} ({}).",
                owner_id,
                domain,
                refusal,
            )
            return None
    return service


def _lookup_failure_arms(exc: BaseException, owner_id: str) -> bool:
    """Whether a save whose profile lookup raised ``exc`` is armed: only when the failure may clear by itself."""
    transient = isinstance(exc, _TRANSIENT_LOOKUP_ERRORS) or is_retryable_contention(exc)
    if transient and not isinstance(exc, _PERMANENT_LOOKUP_ERRORS):
        logger.warning(
            "Sync v2 profile lookup failed for now for owner {}'s completion save ({}); its rows are enqueued "
            "for the sweep to publish.",
            owner_id,
            type(exc).__name__,
        )
        return True
    logger.warning(
        "Sync v2 profile lookup failed for owner {}'s completion save ({}), and would fail again; its rows are "
        "not recorded in the Sync outbox.",
        owner_id,
        type(exc).__name__,
    )
    return False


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
    arming = current_sync_outbox_arming.get()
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
