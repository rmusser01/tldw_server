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
stream finalizer), so another device sees the turn on its next pull. It is best
effort: it reads at most :data:`INLINE_DRAIN_LIMIT` rows, the reply waits for it
at most :data:`INLINE_DRAIN_TIMEOUT_SECONDS`, and nothing it raises reaches the
reply. Rows it leaves (a blocked dataset, a busy fence, a failed provider call
that never reached it) stay pending for the device's next push or pull and the
periodic sweep.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError

# The inline drain's bound: a turn is a handful of rows, and whatever is left waits for the sweep.
INLINE_DRAIN_LIMIT = 50
INLINE_DRAIN_TIMEOUT_SECONDS = 2.0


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


async def drain_after_completion_save(db: Any) -> object | None:
    """Publish the request's outbox rows after its last save: best effort, bounded, never failing the reply.

    Returns the drain's ``SyncOutboxDrainResult``, or ``None`` when nothing was
    drained: the request is not armed, its profile lookup failed, the drain
    failed, or it ran past :data:`INLINE_DRAIN_TIMEOUT_SECONDS`. A drain that
    runs past the bound is left to finish on its own; it is safe to overlap
    with any other drain, since nothing is published twice.
    """
    arming = current_sync_outbox_arming.get()
    if arming is None or arming.sync_service is None or db is None:
        return None
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(_drain_owner_outbox, db, arming), timeout=INLINE_DRAIN_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        logger.info(
            "Sync outbox: the inline drain for owner {} ran past {}s; the rest is left to the next drain.",
            arming.owner_id,
            INLINE_DRAIN_TIMEOUT_SECONDS,
        )
    except CharactersRAGDBError as exc:
        logger.warning(
            "Sync outbox: the inline drain for owner {} could not read the outbox ({}).",
            arming.owner_id,
            type(exc).__name__,
        )
    except Exception as exc:  # noqa: BLE001 - Sync never fails the reply (decision 20)
        logger.warning("Sync outbox: the inline drain for owner {} failed ({}).", arming.owner_id, type(exc).__name__)
    return None


def _drain_owner_outbox(db: Any, arming: SyncOutboxArming) -> object:
    """Drain the owner's outbox once, in a ChaCha operation of its own.

    The request's operation shares one connection between its threads, and a
    drain left behind by the bound may outlive it; its own operation gives it
    its own checkout and returns it when it ends.
    """
    from tldw_Server_API.app.core.Sync.v2 import outbox  # Sync core loads only when a save is armed

    with chacha_operation(independent=True):
        return outbox.drain_sync_outbox(
            db, user_id=arming.owner_id, sync_service=arming.sync_service, limit=INLINE_DRAIN_LIMIT
        )
