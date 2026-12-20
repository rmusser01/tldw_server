"""Qualify native Note attachment ownership before erasing any dependency."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import ExitStack
from dataclasses import dataclass

from tldw_Server_API.app.core.DB_Management.legacy_attachment_source import (
    LegacyAttachmentSource,
    LegacyAttachmentSourceError,
    legacy_attachment_note_directory,
)
from tldw_Server_API.app.core.Sync_Contracts.attachment_refs_v2 import (
    AttachmentRefV2ValidationError,
    parse_attachment_ref_v2_payload,
)
from tldw_Server_API.app.core.Utils.sync_wire.errors import SyncNotePurgedError, SyncStoreError

from . import notes_purge_blob_custody as custody


def _refuse():
    raise SyncStoreError("notes_purge_scope_unverified")


def _object(raw):
    try:
        return json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, RecursionError):
        _refuse()


def _legacy_source(owner, note):
    """Inspect names only, without following links or creating the legacy directory."""
    path = legacy_attachment_note_directory(owner, note)
    try:
        flags = LegacyAttachmentSource._secure_open_flags(directory=True)
        with ExitStack() as stack:
            base = os.open(path.parent, flags)
            stack.callback(os.close, base)
            directory = os.open(path.name, flags, dir_fd=base)
            stack.callback(os.close, directory)
            with os.scandir(directory) as entries:
                return next(entries, None) is not None
    except FileNotFoundError:
        return False
    except (OSError, LegacyAttachmentSourceError):
        _refuse()


def _session_parent(domain, entity, metadata):
    if domain == "notes.note":
        return entity
    if domain == "attachment.ref":
        data = _object(metadata)
        if data is not None and not isinstance(data, dict):
            _refuse()
        intent = (data or {}).get("notes_attachment_intent")
        if isinstance(intent, dict):
            return intent.get("note_id")
    return None


def _sessions_for_note(sync, sc, dataset, note):
    candidates = sync.execute(
        "SELECT attachment_id,domain,entity_id,metadata_json FROM sync_blob_upload_sessions WHERE dataset_id=? "
        "AND (entity_id=? OR metadata_json LIKE ?)",
        (dataset, note, "%" + note + "%"),
        connection=sc,
    ).rows
    return {
        x["attachment_id"]
        for x in candidates
        if _session_parent(x["domain"], x["entity_id"], x["metadata_json"]) == note
    }


def ensure_attachment_schema(sync, connection):
    custody.ensure_schema(sync, connection)
    sync.execute(
        """CREATE TABLE IF NOT EXISTS sync_notes_purge_attachment_ids (
           dataset_id TEXT NOT NULL, attachment_id TEXT NOT NULL, owner_id TEXT NOT NULL, note_id TEXT NOT NULL,
           incarnation TEXT NOT NULL, purge_id TEXT NOT NULL, managed_bytes TEXT NOT NULL,
           PRIMARY KEY(dataset_id,attachment_id))""",
        connection=connection,
    )
    sync.execute(
        "CREATE INDEX IF NOT EXISTS idx_sync_notes_purge_attachment_note ON "
        "sync_notes_purge_attachment_ids(owner_id,dataset_id,note_id)",
        connection=connection,
    )


def require_attachment_writable(
    sync, connection, dataset, attachment_id, domain=None, entity=None, metadata=None, payload_hash=None
):
    """Serialize with the dataset decision and reject old identifiers and new children of a purged Note."""
    from .notes_deletion_home import NotesDeletionHome, _bindings

    scope = sync._get_dataset_row_for_update(dataset, connection=connection)
    if scope is None:
        return
    owner = str(scope["owner_user_id"])
    if (
        dataset not in _bindings(owner)
        and not sync.execute_notes(
            owner,
            "SELECT 1 FROM sync_notes_deletion_home WHERE owner_id=? AND dataset_id=?",
            (owner, dataset),
            connection=connection,
        ).rows
    ):
        return
    NotesDeletionHome(sync).require_ready(owner, dataset, connection=connection)
    if (
        payload_hash
        and sync.execute_notes(
            owner,
            "SELECT 1 FROM sync_notes_purge_blob_receipts WHERE dataset_id=? AND digest=?",
            (dataset, payload_hash),
            connection=connection,
        ).rows
    ):
        raise SyncNotePurgedError()
    note = _session_parent(domain, entity, metadata)
    if (
        note
        and sync.execute_notes(
            owner,
            "SELECT 1 FROM sync_notes_deletion_barriers WHERE owner_id=? AND dataset_id=? AND note_id=?",
            (owner, dataset, note),
            connection=connection,
        ).rows
    ) or is_reserved(sync, connection, dataset, attachment_id, owner):
        raise SyncNotePurgedError()


def is_reserved(sync, sc, dataset, attachment, owner):
    return bool(
        sync.execute_notes(
            owner,
            "SELECT 1 FROM sync_notes_purge_attachment_ids WHERE dataset_id=? AND attachment_id=?",
            (dataset, attachment),
            connection=sc,
        ).rows
    )


@dataclass(frozen=True)
class OwnedAttachment:
    """A consent witness and byte disposition, confined to the authenticated product transaction."""

    identity: str
    witness: str
    state: str
    blobs: tuple[custody.RetiredBlob, ...]
    sessions: tuple[tuple[str, str, str], ...]


def _live_shared_blob(sync, sc, pc, owner, dataset, ref, blob, selected_notes):
    """A second current product grant must identify the same available owner-scoped immutable blob."""
    if blob["owner_user_id"] != owner or blob["attachment_id"] == ref or blob["status"] != "available":
        return False
    holders = sync.execute(
        "SELECT h.object_id,e.object_revision,e.payload_hash,b.blob_hash FROM sync_current_heads h "
        "JOIN sync_envelopes e ON h.latest_server_cursor=e.server_sequence AND h.dataset_id=e.dataset_id "
        "JOIN sync_attachment_revision_bindings b ON b.dataset_id=h.dataset_id AND b.attachment_id=h.object_id "
        "AND b.attachment_revision=e.object_revision WHERE h.dataset_id=? AND h.domain='attachment.ref' "
        "AND e.adapter_version=2 AND e.operation='upsert' AND e.status='accepted' AND e.apply_status='applied' AND b.resolved_blob_id=? AND b.retention_released_at IS NULL",
        (dataset, blob["blob_id"]),
        connection=sc,
    ).rows
    for h in holders:
        grant = pc.execute(
            "SELECT note_id,version,object_hash,blob_hash,deleted FROM note_attachments "
            "WHERE client_id=? AND dataset_id=? AND attachment_id=?",
            (owner, dataset, h["object_id"]),
        ).fetchone()
        if (
            grant
            and not grant["deleted"]
            and grant["note_id"] not in selected_notes
            and grant["version"] == h["object_revision"]
            and grant["object_hash"] == h["payload_hash"]
            and grant["blob_hash"] == h["blob_hash"] == blob["payload_hash"]
        ):
            return True
    return False


def inspect_attachments(sync, sc, pc, owner, dataset, note, selected_notes):
    """Return provable inline payloads and canonical references; uncertain independent custody fences the selection."""
    if _legacy_source(owner, note):
        _refuse()
    if sync.execute(
        "SELECT 1 FROM sync_notes_attachment_source_map WHERE dataset_id=? AND note_id=?",
        (dataset, note),
        connection=sc,
    ).rows:
        _refuse()
    product = pc.execute(
        "SELECT client_id,dataset_id,attachment_id,note_id,blob_hash,object_hash,version,source_kind "
        "FROM note_attachments WHERE note_id=?",
        (note,),
    ).fetchall()
    by_id = {}
    for row in product:
        if row["client_id"] != owner or row["dataset_id"] != dataset or row["source_kind"] == "legacy_bootstrap":
            _refuse()
        by_id[row["attachment_id"]] = row
    ids = set(by_id) | _sessions_for_note(sync, sc, dataset, note)
    for query in (
        "SELECT attachment_id FROM sync_attachments WHERE dataset_id=? AND domain='notes.note' AND entity_id=?",
        "SELECT DISTINCT entity_id AS attachment_id FROM sync_envelopes WHERE dataset_id=? AND domain='attachment.ref' AND parent_id=?",
        "SELECT attachment_id FROM sync_notes_purge_attachment_ids WHERE dataset_id=? AND note_id=?",
    ):
        ids.update(r["attachment_id"] for r in sync.execute_notes(owner, query, (dataset, note), connection=sc).rows)
    result = []
    for ref in sorted(ids):
        inline = sync.execute(
            "SELECT domain,entity_id,payload_hash,metadata_json FROM sync_attachments WHERE dataset_id=? "
            "AND attachment_id=?",
            (dataset, ref),
            connection=sc,
        ).rows
        physical = by_id.get(ref)
        wires = sync.execute(
            "SELECT adapter_version,operation,parent_id,payload_json,payload_clear_json,payload_hash,client_envelope_id,mutation_step_count "
            "FROM sync_envelopes WHERE dataset_id=? AND domain='attachment.ref' AND entity_id=? ORDER BY server_sequence",
            (dataset, ref),
            connection=sc,
        ).rows
        bindings = sync.execute(
            "SELECT attachment_revision,blob_hash,resolved_blob_id FROM sync_attachment_revision_bindings "
            "WHERE dataset_id=? AND attachment_id=? ORDER BY attachment_revision",
            (dataset, ref),
            connection=sc,
        ).rows
        sessions = custody.completed_sessions(sync, sc, owner, dataset, note, ref)
        if sync.execute(
            "SELECT 1 FROM sync_notes_attachment_source_map WHERE dataset_id=? AND attachment_id=?",
            (dataset, ref),
            connection=sc,
        ).rows:
            _refuse()
        if pc.execute(
            "SELECT 1 FROM note_attachments WHERE client_id=? AND dataset_id=? AND attachment_id=? AND note_id<>?",
            (owner, dataset, ref, note),
        ).fetchone():
            _refuse()
        hashes = set()
        proof = []
        for w in wires:
            if w["adapter_version"] != 2 or w["parent_id"] != note or (w["mutation_step_count"] or 1) > 1:
                _refuse()
            try:
                payload = parse_attachment_ref_v2_payload(
                    w["operation"], _object(w["payload_json"]) or _object(w["payload_clear_json"])
                )
            except AttachmentRefV2ValidationError:
                _refuse()
            if str(payload.attachment_id) != ref or str(payload.parent_object_id) != note:
                _refuse()
            hashes.add(payload.blob_hash)
            proof.append([w["client_envelope_id"], w["payload_hash"]])
        if physical:
            hashes.add(physical["blob_hash"])
            proof.append([physical["version"], physical["object_hash"]])
        if inline:
            i = inline[0]
            if not (
                i["domain"] == "notes.note"
                and i["entity_id"] == note
                or i["domain"] == "attachment.ref"
                and i["entity_id"] == ref
                and (physical or wires)
            ):
                _refuse()
            hashes.add(i["payload_hash"])
            proof.append([i["payload_hash"], i["metadata_json"]])
        reserved = sync.execute_notes(
            owner,
            "SELECT note_id,owner_id,managed_bytes FROM sync_notes_purge_attachment_ids WHERE dataset_id=? AND attachment_id=?",
            (dataset, ref),
            connection=sc,
        ).rows
        if reserved and (reserved[0]["note_id"], reserved[0]["owner_id"]) != (note, owner):
            _refuse()
        if bindings and not (wires or physical or reserved):
            _refuse()
        hashes.update(b["blob_hash"] for b in bindings)
        proof.extend([b["attachment_revision"], b["blob_hash"], b["resolved_blob_id"]] for b in bindings)
        state = "erased"
        associated = sync.execute(
            "SELECT blob_id,attachment_id,owner_user_id,status,payload_hash FROM sync_blob_objects "
            "WHERE dataset_id=? AND attachment_id=?",
            (dataset, ref),
            connection=sc,
        ).rows
        retired = []
        if sessions and not (physical or wires or reserved):
            _refuse()
        hashes.update(row["payload_hash"] for row in associated)
        proof.extend(sessions)
        for digest in sorted(hashes):
            blobs = sync.execute(
                "SELECT blob_id,attachment_id,owner_user_id,status,payload_hash FROM sync_blob_objects "
                "WHERE dataset_id=? AND payload_hash=?",
                (dataset, digest),
                connection=sc,
            ).rows
            if any(
                b["resolved_blob_id"] and not any(obj["blob_id"] == b["resolved_blob_id"] for obj in blobs)
                for b in bindings
                if b["blob_hash"] == digest
            ):
                _refuse()
            for blob in blobs:
                if _live_shared_blob(sync, sc, pc, owner, dataset, ref, blob, selected_notes):
                    state = "retained_shared"
                    proof.append([blob["blob_id"], state])
                else:
                    if pc.execute(
                        "SELECT 1 FROM note_attachments WHERE client_id=? AND dataset_id=? AND blob_hash=? "
                        "AND attachment_id<>? LIMIT 1",
                        (owner, dataset, digest, ref),
                    ).fetchone():
                        _refuse()
                    bound = any(b["resolved_blob_id"] == blob["blob_id"] and b["blob_hash"] == digest for b in bindings)
                    owned_inline = bool(inline and inline[0]["payload_hash"] == digest)
                    retired_blob = custody.qualify(sync, sc, owner, dataset, note, ref, blob, owned_inline or bound)
                    retired.append(retired_blob)
                    proof.append([blob["blob_id"], retired_blob.key, retired_blob.state])
            other_rows = sync.execute(
                "SELECT domain,entity_id FROM sync_attachments WHERE dataset_id=? AND payload_hash=? "
                "AND attachment_id<>?",
                (dataset, digest, ref),
                connection=sc,
            ).rows
            if any(r["domain"] != "notes.note" or r["entity_id"] not in selected_notes for r in other_rows):
                state = "retained_shared"
        # Never upgrade a known retention disposition on a partial restore.
        if reserved and reserved[0]["managed_bytes"] == "retained_shared":
            state = "retained_shared"
        witness = hashlib.sha256(
            json.dumps([note, ref, proof, state], sort_keys=True, default=str).encode()
        ).hexdigest()
        result.append(OwnedAttachment(ref, witness, state, tuple(retired), tuple(sessions)))
    return result


def erase_attachments(sync, sc, pc, barrier, attachments):
    dataset, note, owner = barrier["dataset_id"], barrier["note_id"], barrier["owner_id"]
    for ref in attachments:
        previous = sync.execute_notes(
            owner,
            "SELECT owner_id,note_id,incarnation,purge_id FROM sync_notes_purge_attachment_ids "
            "WHERE dataset_id=? AND attachment_id=?",
            (dataset, ref.identity),
            connection=sc,
        ).rows
        if previous and tuple(previous[0][k] for k in ("owner_id", "note_id", "incarnation", "purge_id")) != (
            owner,
            note,
            barrier["incarnation"],
            barrier["purge_id"],
        ):
            _refuse()
        sync.execute_notes(
            owner,
            "INSERT INTO sync_notes_purge_attachment_ids(dataset_id,attachment_id,owner_id,note_id,incarnation,purge_id,managed_bytes) "
            "VALUES(?,?,?,?,?,?,?) ON CONFLICT(dataset_id,attachment_id) DO UPDATE SET managed_bytes=excluded.managed_bytes",
            (dataset, ref.identity, owner, note, barrier["incarnation"], barrier["purge_id"], ref.state),
            connection=sc,
        )
        custody.install(sync, sc, barrier, ref)
        pc.execute(
            "DELETE FROM note_attachments WHERE client_id=? AND dataset_id=? AND note_id=? AND attachment_id=?",
            (owner, dataset, note, ref.identity),
        )
        sync.execute(
            "INSERT INTO sync_notes_purge_retired_envelopes(dataset_id,client_envelope_id,device_id,client_sequence) "
            "SELECT dataset_id,client_envelope_id,device_id,client_sequence FROM sync_envelopes "
            "WHERE dataset_id=? AND domain='attachment.ref' AND entity_id=? "
            "ON CONFLICT(dataset_id,client_envelope_id) DO NOTHING",
            (dataset, ref.identity),
            connection=sc,
        )
        for table, field in (
            ("sync_conflicts", "entity_id"),
            ("sync_current_heads", "object_id"),
            ("sync_object_state", "object_id"),
            ("sync_envelopes", "entity_id"),
        ):
            sync.execute(
                f"DELETE FROM {table} WHERE dataset_id=? AND domain='attachment.ref' AND {field}=?",  # nosec B608 - private constants
                (dataset, ref.identity),
                connection=sc,
            )
        sync.execute(
            "DELETE FROM sync_attachment_revision_bindings WHERE dataset_id=? AND attachment_id=?",
            (dataset, ref.identity),
            connection=sc,
        )
        sync.execute(
            "DELETE FROM sync_attachments WHERE dataset_id=? AND attachment_id=?",
            (dataset, ref.identity),
            connection=sc,
        )


def needs_repair(sync, sc, pc, owner, dataset, note):
    if (
        _legacy_source(owner, note)
        or _sessions_for_note(sync, sc, dataset, note)
        or pc.execute("SELECT 1 FROM note_attachments WHERE note_id=? LIMIT 1", (note,)).fetchone()
    ):
        return True
    for query in (
        "SELECT 1 FROM sync_attachments WHERE dataset_id=? AND domain='notes.note' AND entity_id=?",
        "SELECT 1 FROM sync_envelopes WHERE dataset_id=? AND domain='attachment.ref' AND parent_id=?",
        "SELECT 1 FROM sync_notes_attachment_source_map WHERE dataset_id=? AND note_id=?",
        "SELECT 1 FROM sync_notes_purge_attachment_ids r JOIN sync_attachment_revision_bindings a "
        "ON r.dataset_id=a.dataset_id AND r.attachment_id=a.attachment_id WHERE r.dataset_id=? AND r.note_id=?",
        "SELECT 1 FROM sync_notes_purge_attachment_ids r JOIN sync_attachments a "
        "ON r.dataset_id=a.dataset_id AND r.attachment_id=a.attachment_id WHERE r.dataset_id=? AND r.note_id=?",
    ):
        if sync.execute_notes(owner, query + " LIMIT 1", (dataset, note), connection=sc).rows:
            return True
    for table, field in (
        ("sync_current_heads", "object_id"),
        ("sync_object_state", "object_id"),
        ("sync_conflicts", "entity_id"),
        ("sync_envelopes", "entity_id"),
    ):
        if sync.execute_notes(
            owner,
            f"SELECT 1 FROM sync_notes_purge_attachment_ids r JOIN {table} a ON r.dataset_id=a.dataset_id "  # nosec B608
            f"AND r.attachment_id=a.{field} WHERE r.dataset_id=? AND r.note_id=? AND a.domain='attachment.ref' LIMIT 1",
            (dataset, note),
            connection=sc,
        ).rows:
            return True
    if sync.execute_notes(
        owner,
        "SELECT 1 FROM sync_notes_purge_attachment_ids r JOIN sync_blob_objects b ON r.dataset_id=b.dataset_id "
        "AND r.attachment_id=b.attachment_id LEFT JOIN sync_notes_purge_blob_receipts p ON p.dataset_id=b.dataset_id AND p.blob_id=b.blob_id "
        "WHERE r.dataset_id=? AND r.note_id=? AND (p.blob_id IS NULL OR b.status='available' OR b.metadata_json<>'{}' OR "
        "r.purge_id<>p.purge_id OR b.payload_hash<>p.digest OR b.size_bytes<>p.size_bytes OR b.storage_key<>p.storage_key) LIMIT 1",
        (dataset, note),
        connection=sc,
    ).rows:
        return True
    return bool(
        sync.execute_notes(
            owner,
            "SELECT 1 FROM sync_notes_purge_attachment_ids r JOIN sync_blob_upload_sessions a ON r.dataset_id=a.dataset_id "
            "AND r.attachment_id=a.attachment_id WHERE r.dataset_id=? AND r.note_id=? LIMIT 1",
            (dataset, note),
            connection=sc,
        ).rows
    )


def managed_status(service, sync, conn, owner, dataset, purge_id):
    rows = sync.execute_notes(
        owner,
        "SELECT DISTINCT managed_bytes FROM sync_notes_purge_attachment_ids WHERE owner_id=? "
        "AND dataset_id=? AND purge_id=?",
        (owner, dataset, purge_id),
        connection=conn,
    ).rows
    states = {row["managed_bytes"] for row in rows}
    states.update(custody.byte_states(service, sync, conn, owner, dataset, purge_id))
    return next(
        (state for state in ("pending", "unknown", "retained_policy", "retained_shared", "erased") if state in states),
        "unknown",
    )
