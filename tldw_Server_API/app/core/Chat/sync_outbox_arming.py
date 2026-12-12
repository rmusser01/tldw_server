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

Only a conversation the save creates is enqueued: an existing chat already has
its own history, so only its new messages go in.

A save is armed when it persists, is in the global scope (workspace chats are
never routed to Sync), is neither a saved-media analysis nor a versioned
history turn, and its owner has an active Sync v2 profile. A failed profile
lookup arms it too, so a lookup error never loses a publication: the drain
decides. Nothing here calls Sync, so Sync can never fail the save
(decision 20, Q8).

Every unversioned completion sets the variable before its first write, so a
value can never carry into another request's saves, even where a caller runs
the app in its own task (an in-process ASGI transport).

After the request's last save, :func:`drain_after_completion_save` publishes the
owner's pending rows at once (the non-stream reply and the tool loop, or the
stream finalizer), so another device sees the turn on its next pull. It is the
drain a device's push or pull starts (``SyncOutboxRequestDrainer`` in Sync v2
``outbox_drainer.py``), with the same settings: it claims the owner in this
process, drains at most ``SYNC_V2_OUTBOX_DRAIN_BATCH`` rows, and the reply waits
for it at most ``SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC``. A drain still running
then finishes in the background and releases the owner when it ends. An owner
another drain holds is left to that drain, without waiting. Nothing it raises
reaches the reply. Rows it leaves (a blocked dataset, a busy fence, a failed
provider call that never reached it) stay pending for the device's next push or
pull and the periodic sweep.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.config_sections.sync_outbox import (
    SyncOutboxDrainConfig,
    load_sync_outbox_drain_config,
)
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError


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


async def arm_completion_save(
    *,
    owner_id: str | None,
    persists: bool,
    scope_type: str,
    media_analysis: bool,
    versioned: bool,
    lookup_active_profile: Callable[[], object | None],
    tenant_id: str | None = None,
) -> SyncOutboxArming | None:
    """Decide whether this completion's saves are recorded in the outbox, and set it for the request.

    ``lookup_active_profile`` returns the owner's active Sync v2 service, or
    ``None``. It runs only for a save that could be armed, off the event loop.

    ``tenant_id`` is the ``client_id`` of the database the save writes to. On
    PostgreSQL it is the row-level security tenant, and an outbox row for any
    other owner fails the policy and rolls the saved row back with it. The
    per-user database is always bound to its user, so a mismatch is a wiring
    fault: the save goes ahead unarmed, as before the outbox (decision 20).
    """
    arming: SyncOutboxArming | None = None
    if persists and owner_id and scope_type != "workspace" and not media_analysis and not versioned:
        if tenant_id is not None and str(tenant_id) != owner_id:
            logger.warning(
                "A completion save's database is bound to another tenant than its owner; it is not recorded in "
                "the Sync outbox."
            )
            current_sync_outbox_arming.set(None)
            return None
        service: object | None = None
        try:
            service = await asyncio.to_thread(lookup_active_profile)
            active = service is not None
        except Exception as exc:  # noqa: BLE001 - any lookup failure arms; the drain decides
            logger.warning(
                "Sync v2 profile lookup failed for a completion save; its rows are enqueued for the drain to decide "
                "(error_type={})",
                type(exc).__name__,
            )
            active = True
        if active:
            arming = SyncOutboxArming(owner_id, sync_service=service)
    current_sync_outbox_arming.set(arming)
    return arming


async def drain_after_completion_save(db: Any) -> None:
    """Publish the request's outbox rows after its last save: best effort, bounded, never failing the reply.

    Nothing is drained when the request is not armed, its profile lookup
    failed (a drain given no service would drop the rows), the owner has
    nothing pending, or another drain in this process holds the owner. The
    reply waits for one indexed read and at most
    ``SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC`` for the drain.
    """
    arming = current_sync_outbox_arming.get()
    if arming is None or arming.sync_service is None or db is None:
        return
    config = load_sync_outbox_drain_config()
    try:
        await asyncio.to_thread(_drain_owner_outbox, db, arming, config)
    except CharactersRAGDBError as exc:
        logger.warning(
            "Sync outbox: the inline drain for owner {} could not read the outbox ({}).",
            arming.owner_id,
            type(exc).__name__,
        )
    except Exception as exc:  # noqa: BLE001 - Sync never fails the reply (decision 20)
        logger.warning("Sync outbox: the inline drain for owner {} failed ({}).", arming.owner_id, type(exc).__name__)


def _drain_owner_outbox(db: Any, arming: SyncOutboxArming, config: SyncOutboxDrainConfig) -> None:
    """Drain the owner's outbox as a device's push or pull does: claimed, bounded, in operations of its own.

    The drainer claims the owner, runs the drain on its own small thread pool in
    an independent ChaCha operation, waits at most ``config.request_wait_sec``,
    and releases the owner when the drain ends, also after that wait. Its
    pending-row check runs here, in an independent operation too: the
    request's operation shares one connection between its threads, and a read
    there would leave PostgreSQL's implicit transaction open on it.
    """
    from tldw_Server_API.app.core.Sync.v2.outbox_drainer import SyncOutboxRequestDrainer  # loads only when armed

    drainer = SyncOutboxRequestDrainer(db, limit=config.batch_size, wait_sec=config.request_wait_sec)
    with chacha_operation(independent=True):
        drainer(arming.sync_service, user_id=arming.owner_id)
