"""Remove full sync snapshots of a DSR category on its own transaction."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_MEDIA_KEYS = """
INSERT INTO dsr_snapshot_keys
SELECT 'Media', uuid FROM Media WHERE id IN (SELECT id FROM dsr_media)
UNION ALL SELECT 'DocumentVersions', uuid FROM DocumentVersions WHERE media_id IN (SELECT id FROM dsr_media)
UNION ALL SELECT 'Transcripts', uuid FROM Transcripts WHERE media_id IN (SELECT id FROM dsr_media)
UNION ALL SELECT 'MediaChunks', uuid FROM MediaChunks WHERE media_id IN (SELECT id FROM dsr_media)
UNION ALL SELECT 'UnvectorizedMediaChunks', uuid FROM UnvectorizedMediaChunks WHERE media_id IN (SELECT id FROM dsr_media)
"""
_CHAT_KEYS = """
INSERT INTO dsr_snapshot_keys
SELECT 'conversations', id FROM conversations WHERE id IN (SELECT id FROM dsr_chats)
UNION ALL SELECT 'messages', id FROM messages WHERE conversation_id IN (SELECT id FROM dsr_chats)
"""


def stage_snapshot_cleanup(
    execute: Callable[..., Any], category: str, *, pg_owner: str | None = None, ids: list[Any] | None = None
) -> Callable[[], None]:
    """Capture keys before cascading deletes. Run the returned cleanup after triggers.

    The SQLite file supplies owner scope even when a device changes the
    writer label. In shared storage require a matching client as well.
    """

    def exists(query: str) -> bool:
        result = execute(query, ())
        return bool(result.rows) if hasattr(result, "rows") else result.fetchone() is not None

    if pg_owner is None:
        if not exists("SELECT 1 FROM sqlite_master WHERE type='table' AND name='sync_log'"):
            return lambda: None
        by_id = category != "media"
    else:
        if not exists("SELECT 1 WHERE to_regclass('sync_log') IS NOT NULL"):
            return lambda: None
        # Either Media or ChaCha can initialize the shared sync table first.
        by_id = exists(
            "SELECT 1 FROM pg_attribute WHERE attrelid=to_regclass('sync_log') AND attname='entity_id' AND NOT attisdropped"
        )

    execute("CREATE TEMP TABLE dsr_snapshot_keys(entity TEXT, ref TEXT NOT NULL)", ())
    if category == "notes":
        if pg_owner is None:
            execute("INSERT INTO dsr_snapshot_keys SELECT 'notes', id FROM notes", ())
        else:
            execute("INSERT INTO dsr_snapshot_keys SELECT 'notes', id FROM notes WHERE client_id=?", (pg_owner,))
    elif category == "media":
        if pg_owner is None:
            execute(_MEDIA_KEYS, ())
        else:
            execute("WITH dsr_media AS (SELECT unnest(?::bigint[]) AS id) " + _MEDIA_KEYS, (ids,))
    elif category == "chat":
        if pg_owner is None:
            execute(_CHAT_KEYS, ())
        else:
            execute("WITH dsr_chats AS (SELECT unnest(?::text[]) AS id) " + _CHAT_KEYS, (ids,))
    else:
        raise ValueError("Unknown sync category")

    def cleanup() -> None:
        # Keep content-free delete events and original sequence numbers.
        delete = (
            "DELETE FROM sync_log WHERE (CAST(? AS TEXT) IS NULL OR client_id=?) "
            "AND operation IN ('create','update') AND (entity,entity_id) IN (SELECT entity,ref FROM dsr_snapshot_keys)"
            if by_id
            else "DELETE FROM sync_log WHERE (CAST(? AS TEXT) IS NULL OR client_id=?) "
            "AND operation IN ('create','update') AND (entity,entity_uuid) IN (SELECT entity,ref FROM dsr_snapshot_keys)"
        )
        execute(delete, (pg_owner, pg_owner))
        # Roll back if a trigger suppressed a delete or another writer's
        # snapshot makes ownership of an exact shared key ambiguous.
        if exists(
            "SELECT 1 FROM sync_log WHERE operation IN ('create','update') "
            "AND (entity,entity_id) IN (SELECT entity,ref FROM dsr_snapshot_keys) LIMIT 1"
            if by_id
            else "SELECT 1 FROM sync_log WHERE operation IN ('create','update') "
            "AND (entity,entity_uuid) IN (SELECT entity,ref FROM dsr_snapshot_keys) LIMIT 1"
        ):
            raise RuntimeError("Unresolved sync snapshots for erased records")
        execute("DROP TABLE dsr_snapshot_keys", ())

    return cleanup
