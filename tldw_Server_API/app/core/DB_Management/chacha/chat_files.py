"""Ordered native attachments; renderable images retain the normal Chat image owner."""

from __future__ import annotations

import hashlib
from typing import Any

from tldw_Server_API.app.core.Sync_Contracts.chat_files import MAX_FILES, MAX_TOTAL_BYTES, validate_file_info

SQLITE_TABLE = """CREATE TABLE message_files (
    message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK(position>=0 AND position<16),
    display_name TEXT, mime_type TEXT NOT NULL, size_bytes INTEGER NOT NULL CHECK(size_bytes>=0),
    sha256 TEXT NOT NULL, image_position INTEGER, file_data BLOB,
    CHECK ((image_position IS NULL AND file_data IS NOT NULL) OR (image_position IS NOT NULL AND file_data IS NULL)),
    PRIMARY KEY(message_id,position)
)"""
POSTGRES_TABLE = SQLITE_TABLE.replace(" BLOB", " BYTEA")


def save_files(conn, message_id: str, files: list[dict]) -> None:
    image_index = 0
    for index, file in enumerate(files):
        mime, data = file["mime_type"], file["data"]
        image = mime.startswith("image/")
        conn.execute(
            "INSERT INTO message_files(message_id,position,display_name,mime_type,size_bytes,sha256,image_position,file_data) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (
                message_id,
                index,
                file["display_name"],
                mime,
                len(data),
                hashlib.sha256(data).hexdigest(),
                image_index if image else None,
                None if image else data,
            ),
        )
        image_index += int(image)


def live_message_exists(conn: Any, message_id: str, chat_id: str) -> bool:
    """Check the saved input on the same transaction as its originals."""
    return conn.execute(
        "SELECT id FROM messages WHERE id=? AND conversation_id=? AND deleted=?",
        (message_id, chat_id, False),
    ).fetchone() is not None


def owns_live_message(conn: Any, message_id: str, chat_id: str, owner_id: str) -> bool:
    """Require both the message and its owner-scoped conversation to be live."""
    return conn.execute(
        "SELECT m.id FROM messages m JOIN conversations c ON c.id=m.conversation_id "
        "WHERE m.id=? AND c.id=? AND c.client_id=? AND m.deleted=FALSE AND c.deleted=FALSE",
        (message_id, chat_id, owner_id),
    ).fetchone() is not None


def read_files(conn, message_id: str) -> list[dict[str, Any]]:
    """Read one bounded native message, preserving ordered legacy images."""
    meta = [
        dict(r)
        for r in conn.execute(
            "SELECT position,display_name,mime_type,size_bytes,sha256,image_position,length(file_data) AS actual_size "
            "FROM message_files WHERE message_id=? ORDER BY position LIMIT 17",
            (message_id,),
        ).fetchall()
    ]
    images = [
        dict(r)
        for r in conn.execute(
            "SELECT position, image_mime_type AS mime_type, length(image_data) AS size_bytes FROM message_images "
            "WHERE message_id=? ORDER BY position LIMIT 17",
            (message_id,),
        ).fetchall()
    ]
    if not images:
        primary = conn.execute(
            "SELECT image_mime_type AS mime_type,length(image_data) AS size_bytes FROM messages "
            "WHERE id=? AND (image_data IS NOT NULL OR image_mime_type IS NOT NULL)",
            (message_id,),
        ).fetchone()
        if primary is not None:
            images = [dict(primary, position=None)]
    if len(images) > MAX_FILES or len(meta) > MAX_FILES:
        raise ValueError("Chat attachment count exceeds the file limit")
    if not meta:
        meta = [
            {
                "position": i,
                "display_name": None,
                "mime_type": row["mime_type"],
                "size_bytes": row["size_bytes"],
                "sha256": None,
                "image_position": i,
                "actual_size": None,
            }
            for i, row in enumerate(images)
        ]
    image_count = 0
    total = 0
    for i, row in enumerate(meta):
        validate_file_info(row["mime_type"], row["display_name"], row["size_bytes"])
        total += row["size_bytes"]
        if i != row["position"] or total > MAX_TOTAL_BYTES:
            raise ValueError("Incomplete or oversized Chat attachment set")
        if row["image_position"] is None:
            if row["size_bytes"] != row["actual_size"]:
                raise ValueError("Saved file size differs from metadata")
        else:
            if (
                row["image_position"] != image_count
                or image_count >= len(images)
                or (row["size_bytes"], row["mime_type"])
                != (images[image_count]["size_bytes"], images[image_count]["mime_type"])
            ):
                raise ValueError("Saved image differs from metadata")
            image_count += 1
    if image_count != len(images):
        raise ValueError("Saved Chat image order changed")
    result = []
    for row in meta:
        if row["image_position"] is None:
            source = conn.execute(
                "SELECT file_data AS data FROM message_files WHERE message_id=? AND position=?",
                (message_id, row["position"]),
            ).fetchone()
        else:
            position = images[row["image_position"]]["position"]
            if position is None:
                source = conn.execute("SELECT image_data AS data FROM messages WHERE id=?", (message_id,)).fetchone()
            else:
                source = conn.execute(
                    "SELECT image_data AS data FROM message_images WHERE message_id=? AND position=?",
                    (message_id, position),
                ).fetchone()
        data = bytes(source["data"])
        if row["sha256"] is not None and hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("Saved Chat attachment digest changed")
        result.append({"mime_type": row["mime_type"], "display_name": row["display_name"], "data": data})
    return result


def public_metadata(conn, message_ids: list[str]) -> dict[str, list[dict]]:
    """Read all ordered file descriptors for one page without loading payloads."""
    if not message_ids:
        return {}
    marks = ",".join("?" for _ in message_ids)
    rows = conn.execute(
        "SELECT message_id,position,display_name,mime_type,size_bytes,sha256 FROM message_files "
        f"WHERE message_id IN ({marks}) ORDER BY message_id,position",  # nosec B608: placeholders only
        tuple(message_ids),
    ).fetchall()
    by_message: dict[str, list[dict]] = {}
    for row in rows:
        metadata = dict(row)
        by_message.setdefault(metadata.pop("message_id"), []).append(metadata)
    return by_message
