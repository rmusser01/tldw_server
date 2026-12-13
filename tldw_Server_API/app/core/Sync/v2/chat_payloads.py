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

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError

from .models import normalize_sync_timestamp
from .server_origin import AppliedServerOriginObject

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


def conversation_sync_payload(row: Mapping[str, Any]) -> dict[str, object]:
    """Return the ``chat.conversation`` upsert payload of a stored chat row."""
    return {
        "title": row.get("title"),
        "root_id": row.get("root_id") or row.get("id"),
        "assistant_kind": row.get("assistant_kind"),
        "assistant_id": row.get("assistant_id"),
        "character_id": row.get("character_id"),
        "persona_memory_mode": row.get("persona_memory_mode"),
        "state": row.get("state"),
        "topic_label": row.get("topic_label"),
        "cluster_id": row.get("cluster_id"),
        "source": row.get("source"),
        "external_ref": row.get("external_ref"),
        "rating": row.get("rating"),
        "client_id": row.get("client_id"),
        "scope_type": row.get("scope_type") or "global",
        "workspace_id": row.get("workspace_id"),
    }


def message_sync_payload(row: Mapping[str, Any], owner_id: str) -> dict[str, object]:
    """Return the ``chat.message`` append payload of a stored message row.

    It has the fields of a Sync-routed append. Owner-only history provenance
    is not part of it, and neither are image bytes: a message is published as
    its stored text (owner decision 34).
    """
    timestamp = row.get("timestamp")
    return {
        "conversation_id": str(row["conversation_id"]),
        "parent_message_id": row.get("parent_message_id"),
        "sender": row["sender"],
        "content": row.get("content") or "",
        "timestamp": timestamp if isinstance(timestamp, str) else normalize_sync_timestamp(timestamp),
        "client_id": owner_id,
    }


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
