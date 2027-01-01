"""Build the same whole-note payload for routed and outbox writes."""

from collections.abc import Mapping


def note_sync_payload(note: Mapping[str, object]) -> dict[str, object]:
    """Return only the four fields shared by the Notes v1 upsert contract."""
    return {
        "title": str(note.get("title") or ""),
        "content": str(note.get("content") or ""),
        "conversation_id": note.get("conversation_id"),
        "message_id": note.get("message_id"),
    }
