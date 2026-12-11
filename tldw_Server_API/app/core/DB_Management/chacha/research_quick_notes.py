"""Native Workspace views of explicitly attached canonical Notes."""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha import research_quick_note_tags as tags_store
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError, ConflictError, InputError

# An associated integer row is an empty shell. A missing Notes target can never
# expose a stale body from a clip, shared workspace, or previous incarnation.
PROJECT = """
SELECT w.id, w.workspace_id, w.created_at, w.deleted,
       CASE WHEN l.note_id IS NULL THEN w.title ELSE n.title END AS title,
       CASE WHEN l.note_id IS NULL THEN w.content ELSE n.content END AS content,
       COALESCE(l.tags_json, w.keywords_json) AS keywords_json,
       CASE WHEN n.last_modified > w.last_modified THEN n.last_modified ELSE w.last_modified END AS last_modified,
       w.version + COALESCE(n.version - 1, 0) AS version, l.note_id AS canonical_note_id,
       n.version AS canonical_version
  FROM workspace_notes w
  LEFT JOIN research_quick_note_links l ON l.workspace_id=w.workspace_id AND l.native_note=w.id AND l.owner_id=?
  LEFT JOIN notes n ON n.id=l.note_id AND NOT n.deleted
 WHERE w.workspace_id=? AND (l.note_id IS NULL OR n.id IS NOT NULL)
"""


class ResearchQuickNoteCheckpointPending(CharactersRAGDBError):
    """A native Note request can resume its durable Sync checkpoint."""


def project_sql(ctx):
    if ctx.backend_type == BackendType.POSTGRESQL:
        return PROJECT + " AND (l.note_id IS NULL OR n.client_id=l.owner_id)"
    return PROJECT


def _lock_workspace(ctx, conn, workspace_id):
    query = "SELECT id FROM workspaces WHERE id=? AND NOT deleted AND system_operation_state IS NULL"
    params = (workspace_id,)
    if ctx.backend_type == BackendType.POSTGRESQL:
        query += " AND client_id=? FOR UPDATE"
        params += (ctx.owner_user_id,)
    if conn.execute(query, params).fetchone() is None:
        raise ConflictError("Research workspace unavailable", entity="workspaces", entity_id=workspace_id)


def projection(row) -> dict[str, Any] | None:
    if row is None:
        return None
    result = dict(row)
    if result["canonical_note_id"] is None:
        result.pop("canonical_note_id")
        result.pop("canonical_version")
    return result


def link(store, workspace_id, note_id, owner_id, tags=None, *, conn=None):
    """Attach by exact owner and ID; replay cannot revive an unlinked row."""
    ctx = store._ctx
    if owner_id != ctx.owner_user_id or not note_id:
        raise InputError("Quick Note owner mismatch")
    with nullcontext(conn) if conn is not None else ctx.transaction() as conn:
        _lock_workspace(ctx, conn, workspace_id)
        row = conn.execute(
            "SELECT native_note FROM research_quick_note_links WHERE owner_id=? AND workspace_id=? AND note_id=?",
            (owner_id, workspace_id, note_id),
        ).fetchone()
        if row:
            return projection(
                conn.execute(
                    project_sql(ctx) + " AND w.id=? AND NOT w.deleted", (owner_id, workspace_id, row["native_note"])
                ).fetchone()
            )
        target_sql = "SELECT id FROM notes WHERE id=? AND NOT deleted"
        target_params = (note_id,)
        if ctx.backend_type == BackendType.POSTGRESQL:
            target_sql += " AND client_id=?"
            target_params += (owner_id,)
        if not conn.execute(target_sql, target_params).fetchone():
            raise ConflictError("Canonical Note unavailable", entity="notes", entity_id=note_id)
        tags = tags_store.initial_tags(conn, owner_id, note_id, tags)
        now = ctx.utc_now_iso()
        native_id = conn.execute(
            "INSERT INTO workspace_notes (workspace_id,title,content,keywords_json,created_at,last_modified,deleted,version) "
            "VALUES (?,'','','[]',?,?,FALSE,1) RETURNING id",
            (workspace_id, now, now),
        ).fetchone()["id"]
        conn.execute(
            "INSERT INTO research_quick_note_links(owner_id,workspace_id,native_note,note_id,tags_json,sources_json,messages_json) "
            "VALUES(?,?,?,?,?,'[]','[]')",
            (owner_id, workspace_id, native_id, note_id, json.dumps(tags or [])),
        )
        return projection(
            conn.execute(
                project_sql(ctx) + " AND w.id=? AND NOT w.deleted", (owner_id, workspace_id, native_id)
            ).fetchone()
        )


def search(ctx, workspace_id, tag, query, limit, offset=0):
    """Page explicit links, preserving discoverability of older tagged canonical Notes."""
    params = [ctx.owner_user_id, workspace_id, tag, f"workspace:{workspace_id}"]
    clauses = """
        FROM notes n
        LEFT JOIN research_quick_note_links l ON l.note_id=n.id AND l.owner_id=? AND l.workspace_id=?
        LEFT JOIN workspace_notes w ON w.id=l.native_note AND w.workspace_id=l.workspace_id
        WHERE NOT n.deleted AND (NOT w.deleted OR (l.note_id IS NULL AND EXISTS (
            SELECT 1 FROM note_keywords nk JOIN {keywords} k ON k.id=nk.keyword_id
            WHERE nk.note_id=n.id AND NOT k.deleted AND LOWER(k.keyword) IN (LOWER(?),LOWER(?))
        )))
    """.format(keywords=ctx.map_table("keywords"))  # nosec B608 - native table alias.
    if ctx.backend_type == BackendType.POSTGRESQL:
        clauses += " AND n.client_id=?"
        params.append(ctx.owner_user_id)
    if query.strip():
        literal = query.strip().lower().replace("!", "!!").replace("%", "!%").replace("_", "!_")
        clauses += " AND (LOWER(n.title) LIKE ? ESCAPE '!' OR LOWER(n.content) LIKE ? ESCAPE '!')"
        params.extend([f"%{literal}%", f"%{literal}%"])
    sql = (
        "SELECT n.*, w.id AS workspace_note_id, w.version AS workspace_link_version, w.version + n.version - 1 AS membership_version, l.tags_json AS relation_tags_json "
        + clauses
    )
    sql += " ORDER BY CASE WHEN l.note_id IS NULL THEN 1 ELSE 0 END, n.last_modified DESC, n.id LIMIT ? OFFSET ?"
    rows = []
    for item in ctx.execute_query(sql, (*params, limit, offset)).fetchall():
        row = dict(item)
        row["workspace_tags"] = json.loads(row.pop("relation_tags_json") or "[]")
        rows.append(row)
    return rows


def _complete_native_checkpoint(service, ctx, row, operation):
    """Resume a committed native body edit after a missing Sync checkpoint."""
    from tldw_Server_API.app.core.Sync.v2.materializers.guarded_product_mutation import GuardedProductMutation
    from tldw_Server_API.app.core.Sync.v2.server_origin_batch import (
        materialize_accepted_mutation_group,
        server_origin_mutation_batch_group_id,
    )

    owner = ctx.owner_user_id
    note_id = row["canonical_note_id"]
    receipt_query = (
        "SELECT 1 FROM research_quick_note_browser_receipts WHERE owner_id=? AND operation_id=? "
        "AND workspace_id=? AND note_id=? AND fingerprint=?"
    )
    args = (owner, "native:" + operation, row["workspace_id"], note_id, operation)
    if ctx.execute_query(receipt_query, args).fetchone() is None:
        return False
    dataset = service._profile_manager()._default_personal_dataset(owner)
    if dataset is None:
        return False
    group_id = server_origin_mutation_batch_group_id(
        dataset_id=dataset.dataset_id, source="research-workspace-note-edit", idempotency_key=operation
    )
    group = service.store.list_mutation_group(dataset.dataset_id, group_id)
    if len(group) != 1 or group[0].apply_status not in {"pending", "failed"} or group[0].object_id != note_id:
        return False

    def require_receipt(conn):
        if not conn.execute(receipt_query, args).fetchone():
            raise ConflictError("Committed Research Note receipt is missing", entity="notes", entity_id=note_id)

    replay = GuardedProductMutation(
        "notes.note", note_id, require_receipt, lambda conn, saved_id: None, committed_receipt=lambda conn: True
    )
    return materialize_accepted_mutation_group(
        service=service, dataset=dataset, envelopes=group, guarded_mutations=(replay,)
    ).fully_applied


def update(store, workspace_id, row, updates, expected_version):
    """Edit the canonical body and association tags at their observed heads."""
    from tldw_Server_API.app.core.Sync.v2 import server_origin
    from tldw_Server_API.app.core.Sync.v2.materializers.guarded_product_mutation import (
        GuardedProductMutation,
        ResearchNoteMembershipConflict,
    )
    from tldw_Server_API.app.core.Sync.v2.notes_first_link import capture_existing_note_head
    from tldw_Server_API.app.core.Sync.v2.server_origin_batch import (
        ServerOriginMutationStep,
        SyncServerOriginBatchMaterializationError,
        capture_server_origin_mutation_batch,
    )
    from tldw_Server_API.app.core.Sync.v2.store import SyncStoreError

    ctx = store._ctx
    note_id = row["canonical_note_id"]
    native_id = row["id"]
    owner = ctx.owner_user_id
    canonical_version = row["canonical_version"]
    relation_version = expected_version - canonical_version + 1
    body = {field: updates[field] for field in ("title", "content") if field in updates}
    tags = updates.get("keywords_json")
    service = server_origin.get_active_server_origin_sync_service_for_user(owner) if body else None
    operation = hashlib.sha256(
        json.dumps([workspace_id, native_id, note_id, expected_version, updates], sort_keys=True).encode()
    ).hexdigest()
    if row["deleted"] or row["version"] != expected_version:
        try:
            if service is not None and _complete_native_checkpoint(service, ctx, row, operation) and not row["deleted"]:
                return row
        except SyncStoreError as exc:
            raise ConflictError("Research Note checkpoint requires review", entity="notes", entity_id=note_id) from exc
        raise ConflictError("Quick Note version mismatch", entity="workspace_notes", entity_id=str(native_id))
    saved = None

    def fence(conn):
        lock = " FOR UPDATE" if ctx.backend_type == BackendType.POSTGRESQL else ""
        member = conn.execute(
            "SELECT w.version FROM workspace_notes w JOIN research_quick_note_links l "  # nosec B608 - fixed lock suffix
            "ON l.workspace_id=w.workspace_id AND l.native_note=w.id "
            "WHERE w.id=? AND w.workspace_id=? AND NOT w.deleted AND l.owner_id=? AND l.note_id=?" + lock,
            (native_id, workspace_id, owner, note_id),
        ).fetchone()
        current = conn.execute("SELECT version FROM notes WHERE id=? AND NOT deleted" + lock, (note_id,)).fetchone()  # nosec B608 - fixed lock suffix
        if (
            not member
            or member["version"] != relation_version
            or not current
            or current["version"] != canonical_version
        ):
            raise ConflictError("Quick Note version mismatch", entity="workspace_notes", entity_id=str(native_id))

    def finish(conn, _):
        nonlocal saved
        if tags is not None:
            tags_store.propagate(
                conn,
                owner,
                note_id,
                workspace_id=workspace_id,
                previous=json.loads(row["keywords_json"]),
                updated=json.loads(tags),
                now=ctx.utc_now_iso(),
            )
        # Raw membership versions independently fence tags in the browser editor.
        if not body or (tags is not None and sorted(json.loads(tags)) != sorted(json.loads(row["keywords_json"]))):
            conn.execute(
                "UPDATE workspace_notes SET version=version+1,last_modified=? WHERE workspace_id=? AND id=?",
                (ctx.utc_now_iso(), workspace_id, native_id),
            )

        saved = projection(
            conn.execute(
                project_sql(ctx) + " AND w.id=? AND NOT w.deleted", (owner, workspace_id, native_id)
            ).fetchone()
        )

    if service is None:
        with ctx.transaction() as conn:
            fence(conn)
            if body:
                ctx.db.update_note(note_id, body, canonical_version, conn=conn)
            finish(conn, note_id)
    else:
        # The log and product have independent commits. Use the standard guarded
        # Notes projection to CAS the membership in the body writer's transaction.
        current = ctx.db.get_note_by_id(note_id)
        if not current or current["version"] != canonical_version:
            raise ConflictError("Quick Note version mismatch", entity="workspace_notes", entity_id=str(native_id))
        dataset = service._profile_manager()._default_personal_dataset(owner)
        if dataset is None or capture_existing_note_head(
            service=service, note_db=ctx.db, dataset=dataset, user_id=owner, note=current
        ) not in {"projected", "captured"}:
            raise ConflictError("Canonical Note head requires review", entity="notes", entity_id=note_id)
        fields = {key: current.get(key) for key in ("title", "content", "conversation_id", "message_id")}
        fields.update(body)
        source = "research-workspace-note-edit"

        def guard_before(conn):
            try:
                fence(conn)
            except ConflictError as exc:
                raise ResearchNoteMembershipConflict() from exc

        def guard_after(conn, saved_id):
            try:
                finish(conn, saved_id)
                conn.execute(
                    "INSERT INTO research_quick_note_browser_receipts(owner_id,operation_id,workspace_id,note_id,fingerprint) VALUES(?,?,?,?,?)",
                    (owner, "native:" + operation, workspace_id, note_id, operation),
                )
            except ConflictError as exc:
                raise ResearchNoteMembershipConflict() from exc

        try:
            result = capture_server_origin_mutation_batch(
                service=service,
                user_id=owner,
                source=source,
                idempotency_key=operation,
                steps=(
                    ServerOriginMutationStep(
                        domain="notes.note",
                        operation="upsert",
                        object_id=note_id,
                        payload=fields,
                        object_revision=canonical_version + 1,
                        routing_metadata={"source": source},
                    ),
                ),
                guarded_mutation=GuardedProductMutation("notes.note", note_id, guard_before, guard_after),
            )
            if not result.fully_applied:
                raise SyncStoreError("Research Note projection is pending")
        except SyncServerOriginBatchMaterializationError as exc:
            if exc.retryable:
                raise ResearchQuickNoteCheckpointPending("Research Note checkpoint pending") from exc
            raise ConflictError("Quick Note changed", entity="workspace_notes", entity_id=str(native_id)) from exc
        except SyncStoreError as exc:
            raise ConflictError(
                "Quick Note change requires review", entity="workspace_notes", entity_id=str(native_id)
            ) from exc
    if not saved:
        raise ConflictError("Quick Note link changed", entity="workspace_notes", entity_id=str(native_id))
    return saved


def browser_attachment(
    store, workspace_id, note_id, operation, tags, member_base, *, validate_only=False, receipt_only=False, conn=None
):
    """Bind one exact Notes save to its membership without replaying a superseded edit."""
    ctx = store._ctx
    owner = ctx.owner_user_id
    if not operation or len(operation) > 256:
        raise InputError("An idempotency key is required for a Research Note")
    operation = "browser:" + operation
    digest = hashlib.sha256(
        json.dumps([workspace_id, note_id, tags, member_base], ensure_ascii=False).encode()
    ).hexdigest()
    lock = " FOR UPDATE" if ctx.backend_type == BackendType.POSTGRESQL else ""
    with nullcontext(conn) if conn is not None else ctx.transaction() as conn:
        # Serialize the initial attachment as well as an update of an existing link.
        if not receipt_only:
            _lock_workspace(ctx, conn, workspace_id)
        receipt = conn.execute(
            "SELECT fingerprint FROM research_quick_note_browser_receipts WHERE owner_id=? AND operation_id=?",
            (owner, operation),
        ).fetchone()
        if receipt and receipt["fingerprint"] != digest:
            raise ConflictError("Research Note receipt mismatch", entity="notes", entity_id=note_id)
        row = conn.execute(
            "SELECT w.id,w.version,w.deleted,l.tags_json FROM research_quick_note_links l JOIN workspace_notes w "  # nosec B608 - fixed lock suffix
            "ON w.id=l.native_note AND w.workspace_id=l.workspace_id JOIN workspaces p ON p.id=w.workspace_id "
            "WHERE l.owner_id=? AND l.workspace_id=? AND l.note_id=? AND NOT p.deleted AND p.system_operation_state IS NULL"
            + lock,
            (owner, workspace_id, note_id),
        ).fetchone()
        if receipt:
            if validate_only or not row or row["deleted"]:
                return None
            return {"workspace_id": workspace_id, "version": row["version"], "tags": json.loads(row["tags_json"])}
        if receipt_only:
            raise ConflictError("Research Note receipt is missing", entity="notes", entity_id=note_id)
        if row and row["deleted"]:
            raise ConflictError("This Note was removed from the workspace", entity="workspace_notes", entity_id=note_id)
        if member_base is not None and (not row or row["version"] != member_base):
            raise ConflictError("Research Note membership changed", entity="workspace_notes", entity_id=note_id)
        if tags is not None:
            if row:
                before = json.loads(row["tags_json"])
                if member_base is None and sorted(before) != sorted(tags):
                    raise ConflictError(
                        "Reload the workspace Note before changing its tags", entity="notes", entity_id=note_id
                    )
                tags_store.initial_tags(conn, owner, note_id, before)
            else:
                tags_store.initial_tags(conn, owner, note_id, tags)
        if validate_only:
            return
        if not row:
            link(store, workspace_id, note_id, owner, tags, conn=conn)
        elif tags is not None and sorted(before) != sorted(tags):
            now = ctx.utc_now_iso()
            tags_store.propagate(
                conn, owner, note_id, workspace_id=workspace_id, previous=before, updated=tags, now=now
            )
            conn.execute(
                "UPDATE workspace_notes SET version=version+1,last_modified=? WHERE workspace_id=? AND id=?",
                (now, workspace_id, row["id"]),
            )
        conn.execute(
            "INSERT INTO research_quick_note_browser_receipts(owner_id,operation_id,workspace_id,note_id,fingerprint) VALUES(?,?,?,?,?)",
            (owner, operation, workspace_id, note_id, digest),
        )
        current = conn.execute(
            "SELECT w.version,l.tags_json FROM research_quick_note_links l JOIN workspace_notes w ON w.id=l.native_note "
            "AND w.workspace_id=l.workspace_id WHERE l.owner_id=? AND l.workspace_id=? AND l.note_id=?",
            (owner, workspace_id, note_id),
        ).fetchone()
        return {"workspace_id": workspace_id, "version": current["version"], "tags": json.loads(current["tags_json"])}
