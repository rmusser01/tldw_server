"""Remove an exclusively owned Notes projection and its historical wire payloads."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from tldw_Server_API.app.core.Utils.sync_wire.errors import SyncStoreError

from . import notes_purge_attachments as attachments
from .backends.base import BackendType
from .chacha.notes_purge_schema import guard_intact
from .notes_deletion_ledger import LedgerUnavailable, identity_digest_row

# Independent sidecars with their own publication, jobs, byte custody or signed history
# require a coordinated cleanup. Their presence blocks this native Notes operation.
_DEPENDENCIES = (
    ("note_clipper_documents", ("note_id",)),
    ("note_clipper_workspace_placements", ("source_note_id",)),
    ("note_studio_documents", ("note_id", "source_note_id")),
    ("moodboard_notes", ("note_id",)),
    ("note_edges", ("from_note_id", "to_note_id")),
    ("notes_knowledge_provenance", ("note_id",)),
    ("note_graph_suggestion_runs", ("source_note_id",)),
    ("note_graph_suggestions", ("source_note_id", "target_note_id")),
    ("note_graph_suggestion_evidence", ("note_id",)),
    ("note_graph_suggestion_operation_receipts", ("source_note_id",)),
    ("note_graph_suggestion_rejection_sets", ("source_note_id",)),
)
_SEMANTIC_TABLES = (
    "note_semantic_note_state",
    "note_semantic_chunks",
    "note_semantic_work",
    "note_semantic_obsolete_vectors",
)
_REF_FIELDS = frozenset(
    (
        "note_id",
        "source_note_id",
        "target_note_id",
        "from_note_id",
        "to_note_id",
        "parent_note_id",
        "parent_id",
        "parent_object_id",
        "attachment_id",
        "object_id",
        "entity_id",
        "stable_key",
    )
)
_NATIVE_TASKS = (
    "task_events",
    "task_note_projections",
    "task_projection_drifts",
    "note_tasks",
)


def _contains_reference(value: Any, identities: set[str]) -> bool:
    if isinstance(value, Mapping):
        return any(
            (key in _REF_FIELDS and isinstance(item, str) and item in identities)
            or (isinstance(item, (list, tuple, dict)) and _contains_reference(item, identities))
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_reference(item, identities) for item in value)
    return isinstance(value, str) and value in identities


def references_note(domain: str, object_id: str, parent_id: str | None, data: Any, note_ids: set[str]) -> bool:
    if domain == "notes.note":
        return object_id in note_ids
    values = note_ids | {prefix + key for prefix in ("note:", "notes.note:") for key in note_ids}
    return parent_id in values or _contains_reference(data, values)


def _assert_independent(sync, sc, product, pc, owner, dataset, note, attachment_ids):
    _check_semantic_ownership(product, pc, owner, dataset, note)
    for table in _NATIVE_TASKS:
        if pc.execute(
            f"SELECT 1 FROM {table} WHERE note_id=? AND (owner_user_id<>? OR dataset_id<>?) LIMIT 1",  # nosec B608
            (note, owner, dataset),
        ).fetchone():
            raise SyncStoreError("notes_purge_scope_unverified")
    # A normal save runs the checklist parser even before Tasks has a dataset. Its
    # completed empty scan belongs to the physical Note through the owner/note FK.
    # Another dataset's records or an unfinished local scan still fence deletion.
    if pc.execute(
        """SELECT 1 FROM note_task_reconciliation_state r
            WHERE r.note_id=? AND (r.owner_user_id<>? OR r.dataset_id<>?)
              AND NOT EXISTS (
                  SELECT 1 FROM notes n WHERE n.id=r.note_id AND n.client_id=r.owner_user_id
                    AND n.client_id=? AND r.dataset_id='local-unbound' AND r.note_version<=n.version
                    AND r.status='clean' AND r.item_count=0 AND r.warning_count=0 AND r.cursor IS NULL
              ) LIMIT 1""",
        (note, owner, dataset, owner),
    ).fetchone():
        raise SyncStoreError("notes_purge_scope_unverified")
    # Activity corrections are immutable cross-record references. A correction chain
    # touching another note must stay under review before any row is removed.
    if pc.execute(
        "SELECT 1 FROM task_events e JOIN task_events c ON e.owner_user_id=c.owner_user_id "
        "AND e.dataset_id=c.dataset_id AND e.id=c.corrects_activity_id WHERE e.owner_user_id=? "
        "AND e.dataset_id=? AND (e.note_id=? OR c.note_id=?) AND e.note_id<>c.note_id LIMIT 1",
        (owner, dataset, note, note),
    ).fetchone():
        raise SyncStoreError("notes_purge_scope_unverified")
    for table in ("task_events", "task_note_projections", "task_projection_drifts"):
        if pc.execute(
            f"SELECT 1 FROM {table} p JOIN note_tasks t ON p.owner_user_id=t.owner_user_id "  # nosec B608
            "AND p.dataset_id=t.dataset_id AND p.task_id=t.id WHERE t.owner_user_id=? AND t.dataset_id=? "
            "AND (p.note_id=? OR t.note_id=?) AND p.note_id<>t.note_id LIMIT 1",
            (owner, dataset, note, note),
        ).fetchone():
            raise SyncStoreError("notes_purge_scope_unverified")
    for table, columns in _DEPENDENCIES:
        where = " OR ".join(f"{column}=?" for column in columns)
        if pc.execute(f"SELECT 1 FROM {table} WHERE {where} LIMIT 1", (note,) * len(columns)).fetchone():  # nosec B608 - private schema constants
            raise SyncStoreError("notes_purge_scope_unverified")
    if pc.execute(
        "SELECT 1 FROM flashcards WHERE source_ref_type IN ('note','notes.note') AND source_ref_id=? LIMIT 1", (note,)
    ).fetchone():
        raise SyncStoreError("notes_purge_scope_unverified")
    for check, args in (
        (
            "SELECT 1 FROM sync_envelopes e JOIN sync_datasets d ON d.dataset_id=e.dataset_id "
            "WHERE d.owner_user_id=? AND e.dataset_id<>? AND e.domain='notes.note' AND e.entity_id=? LIMIT 1",
            (owner, dataset, note),
        ),
        (
            "SELECT 1 FROM sync_envelopes WHERE dataset_id=? AND domain='notes.note' AND entity_id=? "
            "AND mutation_step_count>1 LIMIT 1",
            (dataset, note),
        ),
        ("SELECT 1 FROM sync_notes_attachment_source_map WHERE dataset_id=? AND note_id=? LIMIT 1", (dataset, note)),
    ):
        if sync.execute(check, args, connection=sc).rows:
            raise SyncStoreError("notes_purge_scope_unverified")
    after = 0
    while True:
        rows = sync.execute(
            "SELECT e.dataset_id,e.server_sequence,e.domain,e.entity_id,e.parent_id,e.dependency_json,"
            "e.routing_metadata_json,e.payload_json,e.payload_clear_json FROM sync_envelopes e "
            "JOIN sync_datasets d ON d.dataset_id=e.dataset_id WHERE d.owner_user_id=? "
            "AND e.domain<>'notes.note' AND e.server_sequence>? ORDER BY e.server_sequence LIMIT 128",
            (owner, after),
            connection=sc,
        ).rows
        for row in rows:
            data = [
                json.loads(row[key]) if isinstance(row[key], str) else row[key]
                for key in ("dependency_json", "routing_metadata_json", "payload_json", "payload_clear_json")
            ]
            if (
                row["dataset_id"] == dataset
                and row["domain"] == "attachment.ref"
                and row["entity_id"] in attachment_ids
            ):
                # All wire revisions for this id were checked against the immutable parent.
                continue
            if references_note(row["domain"], row["entity_id"], row["parent_id"], data, {note, *attachment_ids}):
                raise SyncStoreError("notes_purge_scope_unverified")
        if len(rows) < 128:
            return
        after = rows[-1]["server_sequence"]


def _roots(sync, sc, dataset, note):
    return sync.execute(
        "SELECT client_envelope_id,device_id,server_sequence,object_revision,payload_hash,routing_metadata_json "
        "FROM sync_envelopes WHERE dataset_id=? AND entity_id=? AND domain='notes.note' AND adapter_version=1 "
        "AND status='accepted' AND apply_status<>'superseded' ORDER BY server_sequence LIMIT 1",
        (dataset, note),
        connection=sc,
    ).rows


def _row_witness(pc, owner, note):
    row = pc.execute(
        "SELECT COALESCE(origin.root_receipt,r.receipt) AS receipt FROM notes_sync_first_create_receipts r "
        "LEFT JOIN notes_purge_first_link_roots origin ON origin.note_id=r.note_id AND origin.owner_user_id=r.owner_user_id "
        "WHERE r.owner_user_id=? AND r.note_id=?",
        (owner, note),
    ).fetchone()
    return row["receipt"] if row else None


def _proof(key, owner, dataset, note, incarnation, witness):
    data = json.dumps([owner, dataset, note, incarnation, witness], separators=(",", ":")).encode()
    return hmac.digest(key, b"native-note-purge-proof-v1\0" + data, "sha256").hex()


def _physical_owner(sync, sc, product, pc, owner, dataset, note, incarnation, witness, key):
    if not witness:
        return False
    previous = sync.execute_notes(
        owner,
        "SELECT proof FROM sync_notes_purge_product_proofs WHERE owner_id=? AND dataset_id=? AND note_id=? AND incarnation=?",
        (owner, dataset, note, incarnation),
        connection=sc,
    ).rows
    if previous and hmac.compare_digest(previous[0]["proof"], _proof(key, owner, dataset, note, incarnation, witness)):
        return True
    roots = _roots(sync, sc, dataset, note)
    if not roots or roots[0]["client_envelope_id"] != incarnation:
        return False
    return matches_native_root(product, dataset, note, roots[0], witness)


def matches_native_root(product, dataset, note, root, witness):
    """Match the canonical physical Note to its first accepted envelope."""
    incarnation = root["client_envelope_id"]
    routing = root["routing_metadata_json"]
    routing = json.loads(routing) if isinstance(routing, str) else routing
    if root["device_id"] == "server-origin" and routing.get("bootstrap_id") == f"notes-first-link:{dataset}":
        # This witness has an incarnation FK. A delete/recreate of the product row drops it.
        return witness == product.note_store._first_link_source_marker(dataset, note)
    identity = [
        dataset,
        note,
        root["device_id"],
        incarnation,
        root["server_sequence"],
        root["object_revision"] or 1,
        root["payload_hash"],
    ]
    return hmac.compare_digest(
        witness, hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
    )


def _product_lock(product, pc):
    if product.backend_type == BackendType.POSTGRESQL:
        # Include absent rows and concurrent attachment/task inserts from old writers.
        # These locks also cover native upserts that do not pass through Sync.
        tables = ", ".join(
            (
                "notes",
                "note_attachments",
                "notes_provenance_receipts",
                "research_quick_note_links",
                "workspace_notes",
                "flashcards",
                "note_task_scope_authority",
                "note_task_reconciliation_state",
                "note_semantic_index_configs",
                *_SEMANTIC_TABLES,
                *_NATIVE_TASKS,
                *(table for table, _ in _DEPENDENCIES),
            )
        )
        pc.execute("LOCK TABLE " + tables + " IN SHARE ROW EXCLUSIVE MODE")  # nosec B608 - private table constants
    else:
        # A deferred transaction must take its writer lock before checking absence.
        pc.execute("UPDATE notes_purged_identities SET purge_id=purge_id WHERE 0=1")
    if not guard_intact(pc, postgres=product.backend_type == BackendType.POSTGRESQL):
        raise LedgerUnavailable("Notes reservation write guard requires recovery")


def _matches_reviewed_product(sync, connection, dataset, row) -> bool:
    head = sync.get_current_head(dataset, "notes.note", row["id"], connection=connection)
    if not head or head.object_revision != row["version"] or (head.operation == "tombstone") != bool(row["deleted"]):
        return False
    payload = head.payload
    if head.operation == "tombstone" and "content" not in payload:
        # A regular tombstone carries no bytes. The preceding published upsert is
        # the evidence for the trash content that will actually be destroyed.
        rows = sync.execute(
            "SELECT payload_json,payload_clear_json FROM sync_envelopes WHERE dataset_id=? AND domain='notes.note' AND entity_id=? "
            "AND operation='upsert' AND status='accepted' AND apply_status='applied' "
            "AND server_sequence<? ORDER BY server_sequence DESC LIMIT 1",
            (dataset, row["id"], head.server_sequence),
            connection=connection,
        ).rows
        if not rows:
            return False
        for key in ("payload_json", "payload_clear_json"):
            value = rows[0][key]
            value = json.loads(value) if isinstance(value, str) else value
            if isinstance(value, dict) and "content" in value:
                payload = value
                break
    return all(row[k] == payload.get(k) for k in ("title", "content", "conversation_id", "message_id"))


def native_dependency_inventory_visible(product, pc):
    """Filtered product roles cannot prove absence before a native Notes foreign-key cascade."""
    if product.backend_type != BackendType.POSTGRESQL:
        return True
    return not pc.execute(
        "SELECT EXISTS(SELECT 1 FROM pg_constraint fk WHERE fk.contype='f' AND fk.confrelid='notes'::regclass "
        "AND row_security_active(fk.conrelid)) OR row_security_active('note_semantic_note_state') "
        "OR row_security_active('note_graph_suggestion_evidence') OR row_security_active('note_attachments') AS filtered"
    ).fetchone()["filtered"]


def _check_semantic_ownership(product, pc, owner, dataset, note):
    """Only the current managed local vector owner can retire its individually identified work."""
    product.note_semantic_store._set_scope(pc, dataset)
    if not native_dependency_inventory_visible(product, pc):
        raise SyncStoreError("notes_purge_scope_unverified")
    has_data = False
    for table in _SEMANTIC_TABLES:
        for r in pc.execute(
            f"SELECT DISTINCT owner_user_id,dataset_id FROM {table} WHERE note_id=?",  # nosec B608 - fixed table names
            (note,),
        ).fetchall():
            if (r["owner_user_id"], r["dataset_id"]) != (owner, dataset):
                raise SyncStoreError("notes_purge_scope_unverified")
            has_data = True
    if not has_data:
        return
    config = pc.execute(
        "SELECT storage_boundary,vector_backend FROM note_semantic_index_configs "
        "WHERE owner_user_id=? AND dataset_id=?",
        (owner, dataset),
    ).fetchone()
    if (
        not config
        or config["storage_boundary"] not in {"local", "server_local"}
        or config["vector_backend"] not in {"chromadb", "pgvector"}
        or pc.execute(
            "SELECT 1 FROM note_semantic_work WHERE owner_user_id=? AND dataset_id=? AND note_id=? "
            "AND kind='index_note' AND claim_state='claimed' LIMIT 1",
            (owner, dataset, note),
        ).fetchone()
    ):
        raise SyncStoreError("notes_purge_scope_unverified")


def semantic_disposal_pending(service, dataset, note_ids) -> bool:
    """Report queued physical disposal independently of removal from all searchable manifests."""
    product = service.materializers["notes.note"].note_db
    with product.transaction() as pc:
        product.note_semantic_store._set_scope(pc, dataset)
        return any(
            pc.execute(
                "SELECT 1 FROM note_semantic_obsolete_vectors WHERE owner_user_id=? AND dataset_id=? "
                "AND note_id=? LIMIT 1",
                (str(product.owner_user_id), dataset, note),
            ).fetchone()
            for note in note_ids
        )


def _product_for(owner):
    from .sync_owner_storage import chacha_notes_db_for_user

    product = chacha_notes_db_for_user(owner)
    if str(product.owner_user_id) != owner:
        raise LedgerUnavailable("Unverified product Notes owner")
    return product


@contextmanager
def fence_selection(service, scope, items, *, connection) -> Iterator[dict]:
    """Hold the native owner lock across the exact home decision and install before release."""
    from .notes_deletion_home import _bindings, _ledger

    owner, dataset = scope["owner_id"], scope["dataset_id"]
    sync = service.store.db
    product = getattr(service.materializers.get("notes.note"), "note_db", None)
    if product is None or str(product.owner_user_id) != owner:
        raise SyncStoreError("notes_purge_scope_unverified")
    key = _ledger(_bindings(owner)[dataset], sync.backend.config.sqlite_path).key
    sync.execute_notes(
        owner,
        "UPDATE sync_notes_deletion_home SET sequence=sequence WHERE owner_id=?", (owner,), connection=connection
    )
    with product.transaction() as pc:
        _product_lock(product, pc)
        task_count = 0
        witnesses: list[str] = []
        placement_count = 0
        placement_witness = hashlib.sha256()
        selected_notes = {item["note_id"] for item in items}
        for item in sorted(items, key=lambda x: x["note_id"]):
            note, incarnation = item["note_id"], item["incarnation_id"]
            row = product.note_store._locked_source_row(pc, note)
            if row is not None:
                if not _physical_owner(
                    sync, connection, product, pc, owner, dataset, note, incarnation, _row_witness(pc, owner, note), key
                ):
                    raise SyncStoreError("notes_purge_scope_unverified")
                if row["version"] != item["expected_head"]["object_revision"] or not _matches_reviewed_product(
                    sync, connection, dataset, row
                ):
                    raise SyncStoreError("notes_purge_plan_changed")
                if not item["include_active_copies"] and not row["deleted"]:
                    raise SyncStoreError("notes_purge_scope_conflict")
            selected = attachments.inspect_attachments(sync, connection, pc, owner, dataset, note, selected_notes)
            _assert_independent(sync, connection, product, pc, owner, dataset, note, {a.identity for a in selected})
            witnesses.extend(a.witness for a in selected)
            placements = pc.execute(
                """SELECT l.workspace_id,l.native_note,l.tags_json,l.sources_json,l.messages_json,w.version,w.deleted
                   FROM research_quick_note_links l LEFT JOIN workspace_notes w ON w.id=l.native_note
                   AND w.workspace_id=l.workspace_id WHERE l.owner_id=? AND l.note_id=? ORDER BY l.workspace_id""",
                (owner, note),
            )
            for placement in placements.fetchall():
                placement_count += 1
                placement_witness.update(json.dumps([note, dict(placement)], sort_keys=True, separators=(",", ":")).encode())
                placement_witness.update(b"\n")
            task_count += pc.execute(
                "SELECT COUNT(*) AS n FROM note_tasks WHERE owner_user_id=? AND dataset_id=? AND note_id=?",
                (owner, dataset, note),
            ).fetchone()["n"]
        counts: dict[str, int | str] = {"attachment_refs": len(witnesses), "task_records": task_count}
        if placement_count:
            counts["workspace_placements"] = placement_count
            counts["_placement_witness"] = placement_witness.hexdigest()
        if witnesses:
            counts["_attachment_witness"] = hashlib.sha256("".join(witnesses).encode()).hexdigest()
        yield counts
        for item in items:
            rows = sync.execute_notes(
                owner,
                "SELECT * FROM sync_notes_deletion_barriers WHERE owner_id=? AND dataset_id=? AND note_id=?",
                (owner, dataset, item["note_id"]),
                connection=connection,
            ).rows
            if rows:
                _erase(sync, connection, product, pc, rows[0], key)


def _erase(sync, sc, product, pc, b, key):
    owner, dataset, note = b["owner_id"], b["dataset_id"], b["note_id"]
    binding = (owner, note, dataset, b["incarnation"], b["purge_id"])
    marker = pc.execute(
        "SELECT * FROM notes_purged_identities WHERE owner_user_id=? AND note_id=?", (owner, note)
    ).fetchone()
    if marker and (marker["dataset_id"], marker["incarnation"], marker["purge_id"]) != binding[2:]:
        raise LedgerUnavailable("Product Notes reservation belongs to a different incarnation")
    row = product.note_store._locked_source_row(pc, note)
    selected_notes = {
        r["note_id"]
        for r in sync.execute_notes(
            owner,
            "SELECT note_id FROM sync_notes_deletion_barriers WHERE owner_id=? AND dataset_id=? AND purge_id=?",
            (owner, dataset, b["purge_id"]),
            connection=sc,
        ).rows
    }
    selected = attachments.inspect_attachments(sync, sc, pc, owner, dataset, note, selected_notes)
    _assert_independent(sync, sc, product, pc, owner, dataset, note, {a.identity for a in selected})
    if row is not None:
        witness = _row_witness(pc, owner, note)
        if not _physical_owner(sync, sc, product, pc, owner, dataset, note, b["incarnation"], witness, key):
            raise LedgerUnavailable("A restored Notes row requires owner reconciliation")
        sync.execute_notes(
            owner,
            "INSERT INTO sync_notes_purge_product_proofs(owner_id,dataset_id,note_id,incarnation,proof) "
            "VALUES(?,?,?,?,?) ON CONFLICT(owner_id,dataset_id,note_id,incarnation) DO NOTHING",
            (owner, dataset, note, b["incarnation"], _proof(key, owner, dataset, note, b["incarnation"], witness)),
            connection=sc,
        )
    pc.execute(
        "INSERT INTO notes_purged_identities(owner_user_id,note_id,dataset_id,incarnation,purge_id) "
        "VALUES(?,?,?,?,?) ON CONFLICT(owner_user_id,note_id) DO NOTHING",
        binding,
    )
    # The legacy integer placement remains an empty tombstone. Neither its private
    # relation metadata nor any historical native title/body survives confirmed purge.
    pc.execute(
        """UPDATE workspace_notes SET deleted=TRUE,title='',content='',keywords_json='[]',version=version+1
           WHERE EXISTS(SELECT 1 FROM research_quick_note_links q WHERE q.owner_id=? AND q.note_id=?
             AND q.native_note=workspace_notes.id AND q.workspace_id=workspace_notes.workspace_id)""", (owner, note),
    )
    pc.execute("DELETE FROM research_quick_note_links WHERE owner_id=? AND note_id=?", (owner, note))
    from .chacha.research_quick_note_origin import retire_restored_origin

    retire_restored_origin(product, pc, owner, dataset, note, key)
    attachments.erase_attachments(sync, sc, pc, b, selected)
    if row is not None:
        generations = pc.execute(
            "SELECT generation_id FROM note_semantic_note_state WHERE owner_user_id=? AND dataset_id=? AND note_id=?",
            (owner, dataset, note),
        ).fetchall()
        if generations:
            # The owner stages each generation's opaque vector IDs for verified
            # disposal. Native foreign keys remove every readable Note manifest.
            product.note_store._mark_note_semantic_tombstone(
                pc,
                dataset_id=dataset,
                note_id=note,
                title=row["title"],
                content=row["content"],
                content_version=row["version"] + 1,
                hard_delete=True,
            )
            pc.execute(
                "DELETE FROM note_semantic_work WHERE owner_user_id=? AND dataset_id=? AND note_id=?",
                (owner, dataset, note),
            )
        # Delete correction leaves first. SQLite RESTRICT is immediate even inside
        # one statement; an invalid cycle fences recovery instead of leaking history.
        task_args = (owner, dataset, note)
        while pc.execute(
            "SELECT 1 FROM task_events WHERE owner_user_id=? AND dataset_id=? AND note_id=? LIMIT 1", task_args
        ).fetchone():
            removed = pc.execute(
                "DELETE FROM task_events WHERE owner_user_id=? AND dataset_id=? AND note_id=? "
                "AND NOT EXISTS (SELECT 1 FROM task_events child WHERE child.owner_user_id=task_events.owner_user_id "
                "AND child.dataset_id=task_events.dataset_id AND child.corrects_activity_id=task_events.id)",
                task_args,
            )
            if removed.rowcount < 1:
                raise LedgerUnavailable("Notes task history requires reconciliation")
        for table in _NATIVE_TASKS[1:]:
            pc.execute(f"DELETE FROM {table} WHERE owner_user_id=? AND dataset_id=? AND note_id=?", task_args)  # nosec B608
        pc.execute("DELETE FROM note_wikilink_edges WHERE source_note_id=? OR target_note_id=?", (note, note))
        # The owner/note FK also removes its checked reconciliation bookkeeping.
        pc.execute("DELETE FROM notes WHERE id=? AND client_id=?", (note, owner))
        for generation in generations:
            product.note_semantic_store._refresh_generation_counts_locked(
                pc, dataset=dataset, generation_id=generation["generation_id"]
            )
    pc.execute("DELETE FROM sync_log WHERE entity='notes' AND entity_id=? AND client_id=?", (note, owner))
    id_field = (
        "(response_json::jsonb ->> 'id')"
        if product.backend_type == BackendType.POSTGRESQL
        else "json_extract(response_json,'$.id')"
    )
    pc.execute(
        "UPDATE notes_provenance_receipts SET response_json=?, request_fingerprint='' "  # nosec B608 - fixed dialect expression
        "WHERE owner_user_id=? AND " + id_field + "=?",
        ('{"note_purged":true}', owner, note),
    )
    # Preserve the actual journal ordinal before erasing its accepted envelope, also on verified restore.
    row = sync.execute(
        """SELECT MAX(server_sequence) AS retired FROM sync_envelopes
           WHERE dataset_id=? AND domain='notes.note' AND adapter_version=1 AND entity_id=?
             AND status='accepted' AND apply_status<>'superseded'""",
        (dataset, note),
        connection=sc,
    ).rows[0]
    retired = row["retired"]
    if retired is not None:
        sync.execute_notes(
            owner,
            """UPDATE sync_notes_deletion_barriers SET retired_notes_cursor=?
               WHERE owner_id=? AND dataset_id=? AND generation=? AND note_id=? AND incarnation=? AND purge_id=?
                 AND (retired_notes_cursor IS NULL OR retired_notes_cursor<?)""",
            (retired, owner, dataset, b["generation"], note, b["incarnation"], b["purge_id"], retired),
            connection=sc,
        )
    sync.execute(
        "INSERT INTO sync_notes_purge_retired_envelopes(dataset_id,client_envelope_id,device_id,client_sequence) "
        "SELECT dataset_id,client_envelope_id,device_id,client_sequence FROM sync_envelopes "
        "WHERE dataset_id=? AND domain='notes.note' AND entity_id=? "
        "ON CONFLICT(dataset_id,client_envelope_id) DO NOTHING",
        (dataset, note),
        connection=sc,
    )
    for table, id_column in (
        ("sync_conflicts", "entity_id"),
        ("sync_current_heads", "object_id"),
        ("sync_object_state", "object_id"),
        ("sync_envelopes", "entity_id"),
    ):
        sync.execute(
            f"DELETE FROM {table} WHERE dataset_id=? AND domain='notes.note' AND {id_column}=?",  # nosec B608 - private constants
            (dataset, note),
            connection=sc,
        )


def verify_projection(sync, sc, owner, dataset, generation, page):
    rows = sync.execute_notes(
        owner,
        "SELECT * FROM sync_notes_deletion_barriers WHERE owner_id=? AND dataset_id=? ORDER BY sequence,note_id",
        (owner, dataset),
        connection=sc,
    ).rows
    digest = hashlib.sha256()
    for b in rows:
        if b["generation"] != generation:
            raise LedgerUnavailable("Notes deletion scope generation changed")
        digest.update(identity_digest_row(b["sequence"], generation, b["purge_id"], b["note_id"], b["incarnation"]))
    if not rows or digest.hexdigest() != page.scope_identity_digest:
        raise LedgerUnavailable("Notes deletion identity projection differs from the verified ledger")
    return rows


def repair_home(home, owner, dataset, binding, page, *, connection=None):
    """Reconcile both independently restorable stores. Never treat a Sync watermark as a product receipt."""
    from .notes_deletion_home import _ledger

    sync = home.db
    rows = verify_projection(sync, connection, owner, dataset, binding["generation"], page)
    product = _product_for(owner)
    pc = product.get_connection()
    if not guard_intact(pc, postgres=product.backend_type == BackendType.POSTGRESQL):
        raise LedgerUnavailable("Notes reservation write guard requires recovery")
    pending = []
    for b in rows:
        note = b["note_id"]
        installed = pc.execute(
            "SELECT 1 FROM notes_purged_identities WHERE owner_user_id=? AND note_id=? "
            "AND dataset_id=? AND incarnation=? AND purge_id=?",
            (owner, note, dataset, b["incarnation"], b["purge_id"]),
        ).fetchone()
        if (
            not installed
            or pc.execute("SELECT 1 FROM research_quick_note_links WHERE owner_id=? AND note_id=? LIMIT 1", (owner, note)).fetchone()
            or attachments.needs_repair(sync, connection, pc, owner, dataset, note)
            or pc.execute("SELECT 1 FROM notes WHERE id=? AND client_id=?", (note, owner)).fetchone()
            or sync.execute(
                "SELECT 1 FROM sync_envelopes WHERE dataset_id=? AND domain='notes.note' AND entity_id=? LIMIT 1",
                (dataset, note),
                connection=connection,
            ).rows
        ):
            pending.append(b)
    if not pending:
        return
    if connection is not None:
        raise LedgerUnavailable("Reconcile restored Notes before admitting the writer")
    key = _ledger(binding, sync.backend.config.sqlite_path).key
    with sync.conflict_resolution_transaction(dataset) as sc, product.transaction() as pc:
        _product_lock(product, pc)
        for b in pending:
            _erase(sync, sc, product, pc, b, key)


def require_writable_envelope(sync, connection, envelope):
    """Under the dataset writer lock, reserve erased Notes, their references and prior request identities."""
    from tldw_Server_API.app.core.Utils.sync_wire.errors import SyncNotePurgedError

    from .notes_deletion_home import NotesDeletionHome, _bindings

    owners = sync.execute(
        "SELECT owner_user_id FROM sync_datasets WHERE dataset_id=?", (envelope.dataset_id,), connection=connection
    ).rows
    if not owners:
        return
    owner = owners[0]["owner_user_id"]
    # An externally accepted decision can outlive the enclosing home transaction.
    homes = sync.execute_notes(
        owner,
        "SELECT dataset_id FROM sync_notes_deletion_home WHERE owner_id=?", (owner,), connection=connection
    ).rows
    scopes = set(_bindings(owner)) | {row["dataset_id"] for row in homes}
    if scopes:
        # Each dataset already holds its own writer lock. Take the shared product
        # owner's fence as well so another dataset cannot publish this identity while
        # the selected home is between its dependency check and external append.
        sync.execute_notes(
            owner,
            "UPDATE sync_notes_deletion_home SET sequence=sequence WHERE owner_id=?", (owner,), connection=connection
        )
        for scope in sorted(scopes):
            NotesDeletionHome(sync).require_ready(owner, scope, connection=connection)
    else:
        return
    identities = sync.execute_notes(
        owner,
        "SELECT note_id FROM sync_notes_deletion_barriers WHERE owner_id=?", (owner,), connection=connection
    ).rows
    if not identities:
        return
    if envelope.domain == "attachment.ref" and attachments.is_reserved(
        sync, connection, envelope.dataset_id, envelope.object_id, owner
    ):
        raise SyncNotePurgedError()
    if references_note(
        envelope.domain,
        envelope.object_id,
        envelope.parent_id,
        [envelope.dependencies, envelope.routing_metadata, envelope.payload],
        {b["note_id"] for b in identities},
    ):
        raise SyncNotePurgedError()
    if sync.execute(
        "SELECT 1 FROM sync_notes_purge_retired_envelopes WHERE dataset_id=? AND "
        "(client_envelope_id=? OR (device_id=? AND client_sequence=?)) LIMIT 1",
        (envelope.dataset_id, envelope.client_envelope_id, envelope.device_id, envelope.client_sequence),
        connection=connection,
    ).rows:
        raise SyncNotePurgedError()
    if envelope.domain == "notes.note":
        # A rewind must not allocate a new Note beneath a cursor returning clients already consumed.
        NotesDeletionHome(sync).retired_notes_cursor(owner, envelope.dataset_id, connection=connection)


def replica_hold(sync, dataset, device):
    """Only an ACK for this registered installation covers its local owner and exact purge."""
    barriers = sync.execute_notes(device.user_id, "SELECT 1 FROM sync_notes_deletion_barriers WHERE dataset_id=? LIMIT 1", (dataset,)).rows
    if not barriers:
        return None
    features = device.capabilities.get("features")
    purge = features.get("notes.purge.v1") if isinstance(features, dict) else None
    pin = purge.get("proof_sha256") if isinstance(purge, dict) and purge.get("version") == 1 else None
    if not isinstance(purge, dict) or not isinstance(pin, str) or not purge.get("available"):
        return "notes_purge_peer_unsupported"
    if not sync.execute_notes(
        device.user_id,
        "SELECT 1 FROM sync_notes_purge_replicas WHERE owner_id=? AND device_id=? AND incarnation=?",
        (device.user_id, device.device_id, pin),
    ).rows:
        return "notes_purge_peer_unsupported"
    missing = sync.execute_notes(
        device.user_id,
        "SELECT 1 FROM sync_notes_deletion_barriers b WHERE b.dataset_id=? AND NOT EXISTS "
        "(SELECT 1 FROM sync_notes_purge_ack a WHERE a.owner_id=b.owner_id AND a.dataset_id=b.dataset_id "
        "AND a.generation=b.generation AND a.purge_id=b.purge_id AND a.sequence=b.sequence "
        "AND a.device_id=? AND a.incarnation=?) LIMIT 1",
        (dataset, device.device_id, pin),
    ).rows
    return "notes_purge_barriers_required" if missing else None
