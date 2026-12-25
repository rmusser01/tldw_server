"""Retire a proven native Note blob grant and hand isolated physical disposal to Sync retention."""

from __future__ import annotations

import hmac
import json
from dataclasses import dataclass
from datetime import datetime, timezone

from tldw_Server_API.app.core.Utils.sync_wire.blob_keys import (
    SyncBlobStoreError,
    legacy_storage_key,
    namespace_storage_key,
)
from tldw_Server_API.app.core.Utils.sync_wire.errors import SyncStoreError


def refuse():
    raise SyncStoreError("notes_purge_scope_unverified")


def ensure_schema(db, conn):
    db.execute(
        """CREATE TABLE IF NOT EXISTS sync_notes_purge_blob_receipts (
        dataset_id TEXT NOT NULL, blob_id TEXT NOT NULL, owner_id TEXT NOT NULL, note_id TEXT NOT NULL,
        attachment_id TEXT NOT NULL, purge_id TEXT NOT NULL, digest TEXT NOT NULL, size_bytes BIGINT NOT NULL,
        storage_key TEXT NOT NULL, disposition TEXT NOT NULL, retired_at TEXT NOT NULL, seal TEXT NOT NULL,
        PRIMARY KEY(dataset_id,blob_id))""",
        connection=conn,
    )
    db.execute(
        "CREATE INDEX IF NOT EXISTS idx_notes_purge_blob_digest ON sync_notes_purge_blob_receipts(dataset_id,digest)",
        connection=conn,
    )
    db.execute(
        "CREATE INDEX IF NOT EXISTS idx_notes_purge_blob_selection ON sync_notes_purge_blob_receipts(dataset_id,purge_id)",
        connection=conn,
    )
    db.execute(
        """CREATE TABLE IF NOT EXISTS sync_notes_purge_blob_uploads (
        dataset_id TEXT NOT NULL, blob_id TEXT NOT NULL, upload_id TEXT NOT NULL, PRIMARY KEY(dataset_id,upload_id))""",
        connection=conn,
    )


@dataclass(frozen=True)
class RetiredBlob:
    id: str
    digest: str
    size: int
    key: str
    state: str


def _other_grants(db, conn, dataset, ref, digest, blob_id):
    # A historical binding outside the selection may still be protected by another record's retention window.
    queries = (
        (
            "SELECT 1 FROM sync_attachment_revision_bindings WHERE dataset_id=? AND attachment_id<>? AND "
            "(blob_hash=? OR resolved_blob_id=?)",
            (dataset, ref, digest, blob_id),
        ),
        (
            "SELECT 1 FROM sync_attachments WHERE dataset_id=? AND attachment_id<>? AND payload_hash=?",
            (dataset, ref, digest),
        ),
        (
            "SELECT 1 FROM sync_blob_upload_sessions WHERE dataset_id=? AND attachment_id<>? AND (payload_hash=? OR blob_id=?)",
            (dataset, ref, digest, blob_id),
        ),
        (
            "SELECT 1 FROM sync_envelopes WHERE dataset_id=? AND domain='attachment.ref' AND entity_id<>? "
            "AND (payload_json LIKE ? OR payload_clear_json LIKE ?)",
            (dataset, ref, "%" + digest + "%", "%" + digest + "%"),
        ),
    )
    return any(db.execute(q + " LIMIT 1", args, connection=conn).rows for q, args in queries)


def qualify(db, conn, owner, dataset, note, ref, blob, strong_reference):
    """Require authenticated parentage, exclusive grants and a recognized physical storage class."""
    from .notes_purge_attachments import is_reserved

    row = db.execute(
        "SELECT * FROM sync_blob_objects WHERE dataset_id=? AND blob_id=?", (dataset, blob["blob_id"]), connection=conn
    ).rows[0]
    old = receipt(db, conn, dataset, row["blob_id"])
    if (
        row["owner_user_id"] != owner
        or row["attachment_id"] != ref
        or row["storage_backend"] != "local_fs"
        or not strong_reference
        and not old
        or row["status"] != "available"
        and not old
    ):
        refuse()
    if _other_grants(db, conn, dataset, ref, row["payload_hash"], row["blob_id"]):
        refuse()
    try:
        if row["storage_key"] == legacy_storage_key(row["payload_hash"]):
            disposition = "retained_policy"
        else:
            ns = db.execute(
                "SELECT storage_namespace_id FROM sync_dataset_storage_namespaces WHERE dataset_id=? AND owner_user_id=?",
                (dataset, owner),
                connection=conn,
            ).rows
            if (
                not ns
                or namespace_storage_key(ns[0]["storage_namespace_id"], row["payload_hash"]) != row["storage_key"]
            ):
                refuse()
            disposition = "pending"
    except SyncBlobStoreError:
        refuse()
    if old and (
        (old["owner_id"], old["note_id"], old["attachment_id"], old["digest"], old["size_bytes"], old["storage_key"])
        != (owner, note, ref, row["payload_hash"], row["size_bytes"], row["storage_key"])
    ):
        refuse()
    if old and not is_reserved(db, conn, dataset, ref, owner) and not strong_reference:
        refuse()
    return RetiredBlob(row["blob_id"], row["payload_hash"], row["size_bytes"], row["storage_key"], disposition)


def completed_sessions(db, conn, owner, dataset, note, ref):
    sessions = db.execute(
        "SELECT * FROM sync_blob_upload_sessions WHERE dataset_id=? AND attachment_id=?",
        (dataset, ref),
        connection=conn,
    ).rows
    for s in sessions:
        metadata = json.loads(s["metadata_json"]) if isinstance(s["metadata_json"], str) else s["metadata_json"]
        grant = metadata.get("_notes_attachment_binding") if isinstance(metadata, dict) else None
        intent = metadata.get("notes_attachment_intent") if isinstance(metadata, dict) else None
        if (
            s["owner_user_id"] != owner
            or s["domain"] != "attachment.ref"
            or s["entity_id"] != ref
            or s["status"] != "complete"
            or not s["blob_id"]
            or not isinstance(grant, dict)
            or not isinstance(intent, dict)
            or any(x.get("note_id") != note or x.get("attachment_id") != ref for x in (grant, intent))
        ):
            refuse()
        rows = db.execute(
            "SELECT 1 FROM sync_blob_objects WHERE dataset_id=? AND owner_user_id=? AND blob_id=? "
            "AND payload_hash=? AND size_bytes=?",
            (dataset, owner, s["blob_id"], s["payload_hash"], s["size_bytes"]),
            connection=conn,
        ).rows
        if not rows:
            refuse()
    return [(s["upload_id"], s["blob_id"], s["payload_hash"]) for s in sessions]


def _seal(db, record):
    from .notes_deletion_home import _bindings, _ledger

    owner, dataset = record["owner_id"], record["dataset_id"]
    key = _ledger(_bindings(owner)[dataset], db.backend.config.sqlite_path).key
    fields = (
        "owner_id",
        "dataset_id",
        "note_id",
        "attachment_id",
        "purge_id",
        "blob_id",
        "digest",
        "size_bytes",
        "storage_key",
        "disposition",
        "retired_at",
    )
    message = json.dumps([record[f] for f in fields], separators=(",", ":")).encode()
    return hmac.digest(key, b"native-Note-purge-blob-v1\0" + message, "sha256").hex()


def install(db, conn, barrier, ref):
    dataset = barrier["dataset_id"]
    for blob in ref.blobs:
        previous = receipt(db, conn, dataset, blob.id)
        retired_at = previous["retired_at"] if previous else datetime.now(timezone.utc).isoformat()
        record = {
            **barrier,
            "blob_id": blob.id,
            "attachment_id": ref.identity,
            "digest": blob.digest,
            "size_bytes": blob.size,
            "storage_key": blob.key,
            "disposition": blob.state,
            "retired_at": retired_at,
        }
        seal = _seal(db, record)
        if previous and not hmac.compare_digest(previous["seal"], seal):
            refuse()
        db.execute_notes(
            barrier["owner_id"],
            "INSERT INTO sync_notes_purge_blob_receipts(dataset_id,blob_id,owner_id,note_id,attachment_id,purge_id,"
            "digest,size_bytes,storage_key,disposition,retired_at,seal) VALUES(?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(dataset_id,blob_id) DO NOTHING",
            (
                dataset,
                blob.id,
                barrier["owner_id"],
                barrier["note_id"],
                ref.identity,
                barrier["purge_id"],
                blob.digest,
                blob.size,
                blob.key,
                blob.state,
                retired_at,
                seal,
            ),
            connection=conn,
        )
        old = receipt(db, conn, dataset, blob.id)
        if old["purge_id"] != barrier["purge_id"]:
            refuse()
        db.execute(
            "UPDATE sync_blob_objects SET status='quarantined',metadata_json='{}' WHERE dataset_id=? AND blob_id=? "
            "AND owner_user_id=? AND status='available'",
            (dataset, blob.id, barrier["owner_id"]),
            connection=conn,
        )
    for upload, blob_id, _ in ref.sessions:
        db.execute(
            "INSERT INTO sync_notes_purge_blob_uploads(dataset_id,blob_id,upload_id) VALUES(?,?,?) "
            "ON CONFLICT(dataset_id,upload_id) DO NOTHING",
            (dataset, blob_id, upload),
            connection=conn,
        )
        db.execute(
            "DELETE FROM sync_blob_chunks WHERE dataset_id=? AND upload_id=?", (dataset, upload), connection=conn
        )
        db.execute(
            "DELETE FROM sync_blob_upload_sessions WHERE dataset_id=? AND upload_id=? AND owner_user_id=?",
            (dataset, upload, barrier["owner_id"]),
            connection=conn,
        )


def receipt(db, conn, dataset, blob_id):
    from .backends.base import BackendType

    query = "SELECT * FROM sync_notes_purge_blob_receipts WHERE dataset_id=? AND blob_id=?"
    if db.backend_type == BackendType.POSTGRESQL:
        owner = db._require_dataset(dataset, connection=conn)["owner_user_id"]
        rows = db.execute_notes(owner, query, (dataset, blob_id), connection=conn).rows
    else:
        rows = db.execute(query, (dataset, blob_id), connection=conn).rows
    return rows[0] if rows else None


def file_absent(store, key):
    if store is None:
        return False
    try:
        store.resolve_storage_key(key).lstat()
    except FileNotFoundError:
        return True
    except (OSError, SyncBlobStoreError):
        pass
    return False


def still_staged(service, db, conn, dataset, blob_id):
    uploads = db.execute(
        "SELECT upload_id FROM sync_notes_purge_blob_uploads WHERE dataset_id=? AND blob_id=?",
        (dataset, blob_id),
        connection=conn,
    ).rows
    return any(not file_absent(service.blob_store, "_uploads/" + r["upload_id"]) for r in uploads)


def byte_states(service, db, conn, owner, dataset, purge):
    rows = db.execute_notes(
        owner,
        "SELECT r.*,b.status,b.storage_key AS live_key,b.size_bytes AS live_size,b.payload_hash AS live_digest FROM sync_notes_purge_blob_receipts r "
        "LEFT JOIN sync_blob_objects b ON b.dataset_id=r.dataset_id AND b.blob_id=r.blob_id "
        "WHERE r.owner_id=? AND r.dataset_id=? AND r.purge_id=?",
        (owner, dataset, purge),
        connection=conn,
    ).rows
    if any(
        not hmac.compare_digest(r["seal"], _seal(db, r))
        or (r["storage_key"], r["size_bytes"], r["digest"]) != (r["live_key"], r["live_size"], r["live_digest"])
        for r in rows
    ):
        return {"unknown"}
    return {
        r["disposition"]
        if r["disposition"] == "retained_policy"
        else "erased"
        if r["status"] == "deleted"
        and file_absent(service.blob_store, r["storage_key"])
        and not still_staged(service, db, conn, dataset, r["blob_id"])
        else "pending"
        for r in rows
    }


def retention_blobs(service, store, dataset, limit):
    """Feed sealed quarantines through the same GC engine, including a physically restored deleted object."""
    rows = store.db.execute_notes(
        dataset.owner_user_id,
        "SELECT r.blob_id,r.storage_key,b.status FROM sync_notes_purge_blob_receipts r "
        "JOIN sync_blob_objects b ON b.dataset_id=r.dataset_id AND b.blob_id=r.blob_id "
        "WHERE r.dataset_id=? AND r.owner_id=? AND r.disposition='pending' AND b.status IN ('quarantined','deleted') "
        "ORDER BY CASE WHEN b.status='quarantined' THEN 0 ELSE 1 END,r.blob_id",
        (dataset.dataset_id, dataset.owner_user_id),
        connection=store._connection,
    ).rows
    found = []
    for r in rows:
        if r["status"] == "deleted" and file_absent(service.blob_store, r["storage_key"]):
            continue
        blob = store.get_blob_object(
            dataset.dataset_id, blob_id=r["blob_id"], owner_user_id=dataset.owner_user_id, include_unavailable=True
        )
        if blob:
            found.append(blob)
        if len(found) == limit:
            break
    return found


def gc_blockers(service, store, dataset, blob, record, window_active, min_age):
    from .notes_deletion_ledger import LedgerUnavailable
    from .notes_purge_cleanup import replica_hold

    blockers = []
    db, conn = store.db, store._connection
    home = service.notes_deletion_home
    if home is None or not home.is_protected(dataset.owner_user_id, dataset.dataset_id):
        return ["retention_notes_deletion_authority_unavailable"]
    try:
        home.require_ready(dataset.owner_user_id, dataset.dataset_id, connection=conn)
        if not hmac.compare_digest(record["seal"], _seal(db, record)):
            return ["retention_blob_binding_invalid"]
    except (LedgerUnavailable, KeyError, ValueError):
        return ["retention_notes_deletion_authority_unavailable"]
    if not db.execute_notes(
        dataset.owner_user_id,
        "SELECT 1 FROM sync_notes_deletion_barriers b JOIN sync_notes_purge_attachment_ids a "
        "ON a.dataset_id=b.dataset_id AND a.owner_id=b.owner_id AND a.purge_id=b.purge_id AND a.note_id=b.note_id "
        "WHERE a.dataset_id=? AND a.owner_id=? AND a.attachment_id=? AND a.note_id=? AND a.purge_id=?",
        (dataset.dataset_id, dataset.owner_user_id, blob.attachment_id, record["note_id"], record["purge_id"]),
        connection=conn,
    ).rows:
        return ["retention_blob_binding_invalid"]
    if record["disposition"] != "pending" or (
        record["owner_id"],
        record["attachment_id"],
        record["digest"],
        record["size_bytes"],
        record["storage_key"],
    ) != (dataset.owner_user_id, blob.attachment_id, blob.payload_hash, blob.size_bytes, blob.storage_key):
        blockers.append("retention_blob_binding_invalid")
    if window_active:
        blockers.append("retention_restore_window_active")
    if min_age and service._retention_window_active(record["retired_at"], min_age):
        blockers.append("retention_tombstone_window_active")
    # A quarantined blob has no ordinary attachment acknowledgments. Its disposal
    # depends on the independent purge receipt from each still-enrolled replica.
    peers = store.list_devices_for_user(dataset.owner_user_id)
    if any(d.device_id != "server-origin" and replica_hold(db, dataset.dataset_id, d) for d in peers):
        blockers.append("retention_blob_ref_unacknowledged")
    if (
        _other_grants(db, conn, dataset.dataset_id, blob.attachment_id, blob.payload_hash, blob.blob_id)
        or db.execute(
            "SELECT 1 FROM sync_blob_upload_sessions WHERE dataset_id=? AND (blob_id=? OR payload_hash=?)",
            (dataset.dataset_id, blob.blob_id, blob.payload_hash),
            connection=conn,
        ).rows
        or db.execute(
            "SELECT 1 FROM sync_attachment_revision_bindings WHERE dataset_id=? AND (resolved_blob_id=? OR blob_hash=?)",
            (dataset.dataset_id, blob.blob_id, blob.payload_hash),
            connection=conn,
        ).rows
        or db.execute(
            "SELECT 1 FROM sync_attachments WHERE dataset_id=? AND payload_hash=?",
            (dataset.dataset_id, blob.payload_hash),
            connection=conn,
        ).rows
        or db.execute(
            "SELECT 1 FROM sync_envelopes WHERE dataset_id=? AND domain='attachment.ref' AND entity_id=?",
            (dataset.dataset_id, blob.attachment_id),
            connection=conn,
        ).rows
        or still_staged(service, db, conn, dataset.dataset_id, blob.blob_id)
    ):
        blockers.append("retention_active_blob_reference")
    return blockers
