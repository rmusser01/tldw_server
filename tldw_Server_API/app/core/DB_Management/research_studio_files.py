"""Temporary Studio upload slots and immutable originals scoped to one native artifact."""

from __future__ import annotations

import base64
import hashlib
import json
import time

from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import BookmarkConflict
from tldw_Server_API.app.core.Sync_Contracts.research_studio import fingerprint
from tldw_Server_API.app.core.Sync_Contracts.research_studio_files import (
    CHUNK_BYTES,
    FILE_TYPES,
    MAX_FILE_BYTES,
    validate_file,
    verify_file,
)

_STAGING_SECONDS = 24 * 60 * 60
_MAX_STAGED_CHUNKS = 8192
_MAX_STAGED_BYTES = 2 * MAX_FILE_BYTES


def _chunk_length(descriptor: dict, index: int) -> int:
    size = descriptor["size_bytes"]
    if type(index) is not int or index < 0 or index * CHUNK_BYTES >= size:
        raise ValueError("Invalid Studio file chunk")
    return min(CHUNK_BYTES, size - index * CHUNK_BYTES)


def _hashes(data: bytes) -> str:
    chunks = [
        hashlib.sha256(memoryview(data)[i : i + CHUNK_BYTES]).hexdigest() for i in range(0, len(data), CHUNK_BYTES)
    ]
    return json.dumps(chunks)


def binding(epoch: str, workspace: str, uid: str, expected: str | None, descriptor: dict) -> str:
    """Bind one pending mutation to an exact manifest, parent and base revision."""
    return fingerprint([epoch, workspace, uid, expected, descriptor])


def decode(descriptor: dict, index: int, data_base64: str) -> bytes:
    """Check size and type before accepting even a replay of an acknowledged upload."""
    # A new artifact has no authoritative kind until its metadata arrives at commit.
    for kind in FILE_TYPES:
        try:
            validate_file(kind, descriptor)
        except ValueError:
            continue
        break
    else:
        raise ValueError("Unsupported Studio file descriptor")
    length = _chunk_length(descriptor, index)
    if len(data_base64) != ((length + 2) // 3) * 4:
        raise ValueError("Invalid Studio file chunk size")
    data = base64.b64decode(data_base64, validate=True)
    if len(data) != length:
        raise ValueError("Invalid Studio file chunk size")
    return data


def replay(conn, key: tuple, intent: str, index: int, data: bytes) -> bool:
    """An exact retry after a lost acknowledgement never reopens a completed transfer."""
    done = conn.execute(
        """SELECT t.binding,t.chunk_hashes FROM research_studio_receipts r
           LEFT JOIN research_studio_transfers t USING(owner_id,dataset_id,device_id,mutation_id)
           WHERE r.owner_id=? AND r.dataset_id=? AND r.device_id=? AND r.mutation_id=?""",
        key,
    ).fetchone()
    if not done:
        return False
    if done["binding"] != intent or json.loads(done["chunk_hashes"])[index] != hashlib.sha256(data).hexdigest():
        raise BookmarkConflict
    return True


def stage(conn, key: tuple, intent: str, index: int, data: bytes, quota: int | None) -> None:
    """Reserve a bounded, expiring chunk under the existing owner lock."""
    owner, now = key[0], int(time.time())
    conn.execute("DELETE FROM research_studio_chunks WHERE owner_id=? AND expires_at<=?", (owner, now))
    mismatch = conn.execute(
        """SELECT 1 FROM research_studio_chunks WHERE owner_id=? AND dataset_id=? AND device_id=?
           AND mutation_id=? AND binding<>? LIMIT 1""",
        (*key, intent),
    ).fetchone()
    if mismatch:
        raise BookmarkConflict
    prior = conn.execute(
        """SELECT data FROM research_studio_chunks WHERE owner_id=? AND dataset_id=? AND device_id=?
           AND mutation_id=? AND chunk_index=?""",
        (*key, index),
    ).fetchone()
    if prior:
        if bytes(prior["data"]) != data:
            raise BookmarkConflict
        return
    usage = conn.execute(
        """SELECT count(*) AS n, COALESCE(sum(length(data)),0) AS used FROM research_studio_chunks WHERE owner_id=?""",
        (owner,),
    ).fetchone()
    limit = _MAX_STAGED_BYTES if quota is None else min(_MAX_STAGED_BYTES, quota)
    if usage["n"] >= _MAX_STAGED_CHUNKS or usage["used"] + len(data) > limit:
        raise BookmarkConflict
    conn.execute(
        """INSERT INTO research_studio_chunks(owner_id,dataset_id,device_id,mutation_id,binding,chunk_index,data,expires_at)
           VALUES(?,?,?,?,?,?,?,?)""",
        (*key, intent, index, data, now + _STAGING_SECONDS),
    )


def consume(conn, key: tuple, intent: str, artifact: dict) -> bytes:
    """Validate the entire ordered transfer before making a native version visible."""
    descriptor = artifact["file"]
    rows = conn.execute(
        """SELECT chunk_index,data FROM research_studio_chunks WHERE owner_id=? AND dataset_id=? AND device_id=?
           AND mutation_id=? AND binding=? AND expires_at>? ORDER BY chunk_index""",
        (*key, intent, int(time.time())),
    ).fetchall()
    if len(rows) != (descriptor["size_bytes"] + CHUNK_BYTES - 1) // CHUNK_BYTES or any(
        row["chunk_index"] != i or len(row["data"]) != _chunk_length(descriptor, i) for i, row in enumerate(rows)
    ):
        raise BookmarkConflict
    data = b"".join(row["data"] for row in rows)
    verify_file(artifact["artifact_type"], descriptor, data)
    return data


def finish(conn, key: tuple, intent: str, data: bytes) -> None:
    """Keep only retry evidence after the native revision and conditional receipt are written."""
    conn.execute(
        """INSERT INTO research_studio_transfers(owner_id,dataset_id,device_id,mutation_id,binding,chunk_hashes)
           VALUES(?,?,?,?,?,?)""",
        (*key, intent, _hashes(data)),
    )
    conn.execute(
        "DELETE FROM research_studio_chunks WHERE owner_id=? AND dataset_id=? AND device_id=? AND mutation_id=?",
        key,
    )


def install(conn, owner: str, workspace: str, artifact: str, descriptor: dict, data: bytes) -> None:
    """Keep verified originals by digest so later metadata-only versions share the same bytes."""
    conn.execute(
        """INSERT INTO research_studio_files(owner_id,workspace_id,artifact_id,sha256,chunk_hashes,data)
           VALUES(?,?,?,?,?,?) ON CONFLICT(owner_id,workspace_id,artifact_id,sha256) DO NOTHING""",
        (owner, workspace, artifact, descriptor["sha256"], _hashes(data), data),
    )


def pin_original(conn, owner: str, uid: str, row: dict, descriptor: dict, data: bytes) -> None:
    """Pin a specialist export only once its complete Studio projection has been validated."""
    changed = conn.execute(
        """UPDATE research_studio_file_items SET native_version=?,generated_descriptor=?
           WHERE owner_id=? AND portable_id=? AND (native_version IS NULL OR native_version<>?)""",
        (row["version"], json.dumps(descriptor), owner, uid, row["version"]),
    )
    if changed.rowcount:
        install(conn, owner, row["workspace_id"], row["id"], descriptor, data)


def resolve(db, conn, row: dict, *, index: int | None = None) -> tuple[dict, bytes]:
    """Return only the verified native original or the authenticated chunk of that original."""
    kind = row["artifact_type"]
    version = row["version_metadata"]
    if "studioFile" in version:
        descriptor = validate_file(kind, version["studioFile"])
    else:
        # Specialist storage can be remote or require an exact deck export. Reuse
        # the observed bytes only while the original native version is unchanged.
        cached = conn.execute(
            """SELECT f.generated_descriptor FROM research_studio_file_items f
               JOIN research_studio_items i ON i.owner_id=f.owner_id AND i.portable_id=f.portable_id
               WHERE i.owner_id=? AND i.native_workspace=? AND i.native_id=? AND f.native_version=?""",
            (db.owner_user_id, row["workspace_id"], row["id"], row["version"]),
        ).fetchone()
        if not cached:
            if index is not None:
                raise BookmarkConflict
            from .research_studio_projection import native_file

            original = native_file(db, row)
            if original is None:
                raise BookmarkConflict
            descriptor, data = original
            verify_file(kind, descriptor, data)
            return descriptor, data
        descriptor = validate_file(kind, json.loads(cached["generated_descriptor"]))
    offset = 0 if index is None else index * CHUNK_BYTES
    length = descriptor["size_bytes"] if index is None else _chunk_length(descriptor, index)
    stored = conn.execute(
        """SELECT substr(data,?,?) AS payload,chunk_hashes FROM research_studio_files
           WHERE owner_id=? AND workspace_id=? AND artifact_id=? AND sha256=? AND length(data)=?""",
        (
            offset + 1,
            length,
            db.owner_user_id,
            row["workspace_id"],
            row["id"],
            descriptor["sha256"],
            descriptor["size_bytes"],
        ),
    ).fetchone()
    if stored is None:
        raise BookmarkConflict
    data = bytes(stored["payload"])
    if index is None:
        verify_file(kind, descriptor, data)
    else:
        hashes = json.loads(stored["chunk_hashes"])
        if len(data) != length or index >= len(hashes) or hashes[index] != hashlib.sha256(data).hexdigest():
            raise BookmarkConflict
    return descriptor, data
