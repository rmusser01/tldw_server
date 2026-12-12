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
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from loguru import logger


@dataclass(frozen=True)
class SyncOutboxArming:
    """The owner whose saves this request records in the Sync v2 outbox."""

    owner_id: str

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
) -> SyncOutboxArming | None:
    """Decide whether this completion's saves are recorded in the outbox, and set it for the request.

    ``lookup_active_profile`` returns the owner's active Sync v2 service, or
    ``None``. It runs only for a save that could be armed, off the event loop.
    """
    arming: SyncOutboxArming | None = None
    if persists and owner_id and scope_type != "workspace" and not media_analysis and not versioned:
        try:
            active = await asyncio.to_thread(lookup_active_profile) is not None
        except Exception as exc:  # noqa: BLE001 - any lookup failure arms; the drain decides
            logger.warning(
                "Sync v2 profile lookup failed for a completion save; its rows are enqueued for the drain to decide "
                "(error_type={})",
                type(exc).__name__,
            )
            active = True
        if active:
            arming = SyncOutboxArming(owner_id)
    current_sync_outbox_arming.set(arming)
    return arming
