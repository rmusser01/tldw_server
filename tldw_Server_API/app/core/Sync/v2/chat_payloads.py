"""The chat payloads the server publishes to Sync v2 (D7 §3.2, #3182).

A ``chat.conversation`` upsert and a ``chat.message`` append are built from the
stored row, so they carry what the owner transaction wrote: the parent and
timestamp of a message, the normalized state of a chat. Routed writes, the
applied captures of the chat routes and the outbox drain all build them here,
so a device receives the same envelope whichever path published the object.

The id-only tombstones carry no content: the id, ``deleted``, the chat of a
message and the owner (§5.2, Q8; #3198).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError

from .chat_first_link import conversation_payload as conversation_sync_payload
from .chat_first_link import message_payload as message_sync_payload
from .server_origin import AppliedServerOriginObject

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


def applied_message_object(db: CharactersRAGDB, message_id: str, owner_id: str) -> AppliedServerOriginObject:
    """Describe a stored message as the ``chat.message`` append other devices receive.

    Raises:
        CharactersRAGDBError: The message is not in the owner's database, or
            is deleted.
    """
    row = db.message_store.get_message_by_id(message_id)
    if row is None:
        raise CharactersRAGDBError(f"Message {message_id} is unavailable for Sync capture.")
    return AppliedServerOriginObject(
        domain="chat.message",
        operation="append",
        object_id=message_id,
        parent_id=str(row["conversation_id"]),
        payload=message_sync_payload(row, owner_id),
    )


def conversation_tombstone_payload(conversation_id: str, owner_id: str) -> dict[str, object]:
    """Return the id-only ``chat.conversation`` tombstone payload, as the chat delete route sends it."""
    return {
        "id": conversation_id,
        "deleted": True,
        "client_id": owner_id,
        "owner_user_id": owner_id,
    }


def message_tombstone_payload(message_id: str, conversation_id: str, owner_id: str) -> dict[str, object]:
    """Return the id-only ``chat.message`` tombstone payload, as the message delete route sends it."""
    return {
        "id": message_id,
        "deleted": True,
        "conversation_id": conversation_id,
        "client_id": owner_id,
        "owner_user_id": owner_id,
    }


__all__ = [
    "applied_message_object",
    "conversation_sync_payload",
    "conversation_tombstone_payload",
    "message_sync_payload",
    "message_tombstone_payload",
]
