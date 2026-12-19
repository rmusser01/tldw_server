"""Bounded workspace Chat staging. Only the native history commit can consume a file."""

import base64
import hashlib
import time

from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import BookmarkConflict
from tldw_Server_API.app.core.DB_Management.chacha.chat_files import read_files, save_files
from tldw_Server_API.app.core.Sync.v2.chat_files import validate_image
from tldw_Server_API.app.core.Sync_Contracts.chat_files import MAX_TOTAL_BYTES, descriptors, validate_descriptor
from tldw_Server_API.app.core.Sync_Contracts.research_chat import CHUNK_BYTES, attachment_scope, fingerprint

_STAGING_SECONDS = 24 * 60 * 60
_MAX_STAGED_CHUNKS = 8192
_MAX_STAGED_BYTES = 2 * MAX_TOTAL_BYTES


def capture(conn, workspace, cid, mid):
    """Check every stored original, including legacy image-only messages."""
    files = read_files(conn, mid)
    for file in files:
        validate_image(file)
    return descriptors(attachment_scope(workspace, cid), mid, files)


def _binding(epoch, workspace, cid, mid, position, descriptor, expected_head):
    return fingerprint([epoch, workspace, cid, mid, position, descriptor, expected_head])


def chunk_size(size: int, index: int) -> int:
    """Count one empty chunk for an empty regular file."""
    if type(index) is not int or index < 0 or index * CHUNK_BYTES >= max(1, size):
        raise ValueError("Invalid Research attachment chunk")
    return min(CHUNK_BYTES, size - index * CHUNK_BYTES)


def decode_chunk(workspace, cid, mid, position, descriptor, index, data_base64):
    """Validate the slot and layout even if the mutation is a completed retry."""
    if any(not key or key.strip() != key or "\0" in key for key in (cid, mid)):
        raise ValueError("Invalid Research attachment parent")
    validate_descriptor(attachment_scope(workspace, cid), mid, position, descriptor)
    expected = chunk_size(descriptor["size_bytes"], index)
    if len(data_base64) != ((expected + 2) // 3) * 4:
        raise ValueError("Invalid Research attachment length")
    data = base64.b64decode(data_base64, validate=True)
    if len(data) != expected:
        raise ValueError("Invalid Research attachment length")
    return data


def stage(conn, key, epoch, workspace, cid, mid, position, descriptor, expected_head, index, data, quota):
    """Admit an idempotent chunk under the locked owner's quota, before publishing anything."""
    owner = key[0]
    now = int(time.time())
    conn.execute("DELETE FROM research_chat_chunks WHERE owner_id=? AND expires_at<=?", (owner, now))
    binding = _binding(epoch, workspace, cid, mid, position, descriptor, expected_head)
    slot = (*key, binding, index)
    prior = conn.execute(
        """SELECT data FROM research_chat_chunks WHERE owner_id=? AND dataset_id=? AND device_id=?
           AND mutation_id=? AND binding=? AND chunk_index=?""",
        slot,
    ).fetchone()
    if prior:
        if bytes(prior["data"]) != data:
            raise BookmarkConflict
        return
    usage = conn.execute(
        """SELECT count(*) AS n,COALESCE(sum(length(data)),0) AS used FROM research_chat_chunks WHERE owner_id=?""",
        (owner,),
    ).fetchone()
    limit = _MAX_STAGED_BYTES if quota is None else min(_MAX_STAGED_BYTES, quota)
    if usage["n"] >= _MAX_STAGED_CHUNKS or usage["used"] + len(data) > limit:
        raise BookmarkConflict
    conn.execute(
        """INSERT INTO research_chat_chunks(owner_id,dataset_id,device_id,mutation_id,binding,chunk_index,expires_at,data)
           VALUES(?,?,?,?,?,?,?,?)""",
        (*slot, now + _STAGING_SECONDS, data),
    )


def consume(conn, key, epoch, workspace, cid, message, expected_head):
    """Verify all ordered files for one message inside the native revision transaction."""
    files = []
    for position, descriptor in enumerate(message.get("attachments", ())):
        binding = _binding(epoch, workspace, cid, message["id"], position, descriptor, expected_head)
        rows = conn.execute(
            """SELECT chunk_index,data FROM research_chat_chunks WHERE owner_id=? AND dataset_id=? AND device_id=?
               AND mutation_id=? AND binding=? AND expires_at>? ORDER BY chunk_index""",
            (*key, binding, int(time.time())),
        ).fetchall()
        size = descriptor["size_bytes"]
        if len(rows) != max(1, (size + CHUNK_BYTES - 1) // CHUNK_BYTES) or any(
            row["chunk_index"] != index or len(row["data"]) != chunk_size(size, index) for index, row in enumerate(rows)
        ):
            raise BookmarkConflict
        data = b"".join(row["data"] for row in rows)
        if len(data) != size or hashlib.sha256(data).hexdigest() != descriptor["sha256"]:
            raise BookmarkConflict
        file = {"display_name": descriptor["display_name"], "mime_type": descriptor["mime_type"], "data": data}
        validate_image(file)
        files.append(file)
    return files


def install(db, conn, mid, files):
    """Align primary image, native ordered images and mixed file order in one transaction."""
    images = [(f["data"], f["mime_type"]) for f in files if f["mime_type"].startswith("image/")]
    primary, mime = images[0] if images else (None, None)
    conn.execute("UPDATE messages SET image_data=?, image_mime_type=? WHERE id=?", (primary, mime, mid))
    conn.execute("DELETE FROM message_files WHERE message_id=?", (mid,))
    conn.execute("DELETE FROM message_images WHERE message_id=?", (mid,))
    db.message_store._insert_message_images(mid, images, conn=conn)
    save_files(conn, mid, files)


def download(conn, message, position, index) -> bytes:
    """Read a verified slot of the observed, current, live message only."""
    descriptors = message.get("attachments", ())
    if type(position) is not int or not 0 <= position < len(descriptors):
        raise BookmarkConflict
    descriptor = descriptors[position]
    length = chunk_size(descriptor["size_bytes"], index)
    data: bytes = read_files(conn, message["id"])[position]["data"]
    if len(data) != descriptor["size_bytes"] or hashlib.sha256(data).hexdigest() != descriptor["sha256"]:
        raise BookmarkConflict
    start = index * CHUNK_BYTES
    return data[start : start + length]


def release(conn, key):
    """Remove only this mutation's staging once the history and receipt can commit together."""
    conn.execute(
        "DELETE FROM research_chat_chunks WHERE owner_id=? AND dataset_id=? AND device_id=? AND mutation_id=?",
        key,
    )
