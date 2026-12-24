"""Temporary Studio upload slots and immutable originals scoped to one native artifact."""

from __future__ import annotations

import base64
import hashlib
import json
import time

from tldw_Server_API.app.core.DB_Management.reading_bookmark_store import BookmarkConflict
from tldw_Server_API.app.core.Utils.sync_wire.research_studio import MAX_ENTRIES, fingerprint, originals
from tldw_Server_API.app.core.Utils.sync_wire.research_studio_files import (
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
    return min(CHUNK_BYTES, int(size) - index * CHUNK_BYTES)


def _chunk_hashes(data: bytes) -> list[str]:
    return [hashlib.sha256(memoryview(data)[i : i + CHUNK_BYTES]).hexdigest() for i in range(0, len(data), CHUNK_BYTES)]


def binding(epoch: str, workspace: str, uid: str, expected: str | None, descriptor: dict) -> str:
    """Bind one pending mutation to an exact manifest, parent and base revision."""
    return fingerprint([epoch, workspace, uid, expected, descriptor])


def chunk_target(descriptors: list[dict], index: int) -> tuple[dict, int]:
    """Map a flat transfer index to a version's descriptor and local chunk offset."""
    if type(index) is not int or index < 0:
        raise ValueError("Invalid Studio chunk index")
    for item in descriptors:
        count = (item["size_bytes"] + CHUNK_BYTES - 1) // CHUNK_BYTES
        if index < count:
            return item, index
        index -= count
    raise ValueError("Unexpected Studio file chunk")


def manifest_files(manifest: dict, kind: str | None = None) -> list[dict]:
    """Accept only structurally valid, bounded manifests before reserving a slot."""
    if not isinstance(manifest, dict):
        raise ValueError("Invalid Studio descriptor")
    items = [manifest]
    if manifest.keys() == {"originals"}:
        items = manifest["originals"]
        if not isinstance(items, list) or not 2 <= len(items) <= MAX_ENTRIES + 1:
            raise ValueError("Invalid Studio file count")
    for candidate in (kind,) if kind else FILE_TYPES:
        try:
            for item in items:
                validate_file(candidate, item)
        except ValueError:
            continue
        break
    else:
        raise ValueError("Unsupported Studio file descriptor")
    if (
        len({item["sha256"] for item in items}) != len(items)
        or sum(item["size_bytes"] for item in items) > _MAX_STAGED_BYTES
    ):
        raise ValueError("Duplicate or oversized Studio originals")
    return items


def decode(descriptor: dict, index: int, data_base64: str) -> bytes:
    """Check each chunk against its original before staging or replay."""
    item, position = chunk_target(manifest_files(descriptor), index)
    length = _chunk_length(item, position)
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


def consume(conn, key: tuple, intent: str, record: dict) -> list[tuple[dict, bytes]]:
    """Verify all originals before publishing any part of the workspace timeline."""
    artifact = record["artifact"]
    descriptors = originals(artifact, record.get("history", []))
    rows = iter(
        conn.execute(
            """SELECT chunk_index,data FROM research_studio_chunks WHERE owner_id=? AND dataset_id=? AND device_id=?
           AND mutation_id=? AND binding=? AND expires_at>? ORDER BY chunk_index""",
            (*key, intent, int(time.time())),
        ).fetchall()
    )
    payload = []
    index = 0
    for descriptor in descriptors:
        parts = []
        for position in range((descriptor["size_bytes"] + CHUNK_BYTES - 1) // CHUNK_BYTES):
            row = next(rows, None)
            if row is None or row["chunk_index"] != index or len(row["data"]) != _chunk_length(descriptor, position):
                raise BookmarkConflict
            parts.append(row["data"])
            index += 1
        data = b"".join(parts)
        verify_file(artifact["artifact_type"], descriptor, data)
        payload.append((descriptor, data))
    if next(rows, None) is not None:
        raise BookmarkConflict
    return payload


def finish(conn, key: tuple, intent: str, payload: list[tuple[dict, bytes]]) -> None:
    """Retain the ordered chunk proofs for exact retries after a lost reply."""
    hashes = [digest for _, data in payload for digest in _chunk_hashes(data)]
    conn.execute(
        """INSERT INTO research_studio_transfers(owner_id,dataset_id,device_id,mutation_id,binding,chunk_hashes)
           VALUES(?,?,?,?,?,?)""",
        (*key, intent, json.dumps(hashes)),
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
        (owner, workspace, artifact, descriptor["sha256"], json.dumps(_chunk_hashes(data)), data),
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
