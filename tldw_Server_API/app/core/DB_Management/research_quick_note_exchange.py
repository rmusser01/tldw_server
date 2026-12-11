"""Exchange typed workspace placements. The Notes journal remains the sole content transport."""

from __future__ import annotations

import json
from contextlib import contextmanager

from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import BookmarkConflict, BookmarkSelectionError
from tldw_Server_API.app.core.DB_Management import notes_purge_cleanup as purge
from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as parents
from tldw_Server_API.app.core.DB_Management import research_source_exchange as sources
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha import research_quick_note_tags
from tldw_Server_API.app.core.DB_Management.chacha.research_quick_note_origin import origin_namespace, portable_origin
from tldw_Server_API.app.core.DB_Management.notes_deletion_home import _bindings, _ledger
from tldw_Server_API.app.core.Sync.v2 import media_originals
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
from tldw_Server_API.app.core.Sync.v2.materializers.satisfied_tombstone import held_by_another_dataset
from tldw_Server_API.app.core.Sync.v2.notes_first_link import capture_existing_note_head
from tldw_Server_API.app.core.Sync.v2.notes_provenance import source_note_payload
from tldw_Server_API.app.core.Sync.v2.server_origin import canonical_payload_hash
from tldw_Server_API.app.core.Sync_Contracts.manual_products import selected_for_device
from tldw_Server_API.app.core.Sync_Contracts.owned_workspaces import encoded, fingerprint
from tldw_Server_API.app.core.Sync_Contracts.research_quick_notes import (
    FEATURE,
    MAX_BYTES,
    MAX_NOTES,
    validate_link,
    validate_record,
)
from tldw_Server_API.app.core.Sync_Contracts.research_sources import canonical_id


def _scope(db, conn, dataset, device, epoch, *, enroll=False, require=True):
    scope, _ = parents._scope(db, conn, dataset, device, epoch, lock=True)
    key = (db.owner_user_id, dataset, device)
    if enroll:
        conn.execute(
            "INSERT INTO research_quick_note_devices(owner_id,dataset_id,device_id) VALUES(?,?,?) ON CONFLICT DO NOTHING",
            key,
        )
    selected = bool(
        conn.execute(
            "SELECT 1 FROM research_quick_note_devices WHERE owner_id=? AND dataset_id=? AND device_id=?", key
        ).fetchone()
    )
    if require and not selected:
        raise BookmarkSelectionError
    return {**scope, "selected": selected}


def selection(db, dataset, device, *, enable_epoch=None):
    with parents._transaction(db) as conn:
        return _scope(db, conn, dataset, device, enable_epoch, enroll=enable_epoch is not None, require=False)


def _workspace(db, conn, uid):
    tenant = " AND w.client_id=i.owner_id" if db.backend_type == BackendType.POSTGRESQL else ""
    lock = " FOR UPDATE OF w" if db.backend_type == BackendType.POSTGRESQL else ""
    row = conn.execute(
        f"""SELECT w.id,w.quick_note_revision FROM owned_workspace_items i JOIN workspaces w ON w.id=i.native_id {tenant}
            WHERE i.owner_id=? AND i.portable_id=? AND {parents._ELIGIBLE}{lock}""",  # nosec B608
        (db.owner_user_id, uid),
    ).fetchone()
    if row is None:
        raise BookmarkConflict
    return row


def _native_rows(conn, owner, ws):
    return conn.execute(
        """SELECT n.id,n.created_at,n.title,n.content,n.keywords_json,l.note_id,l.tags_json,l.sources_json,l.messages_json
           FROM workspace_notes n LEFT JOIN research_quick_note_links l
           ON l.workspace_id=n.workspace_id AND l.native_note=n.id AND l.owner_id=?
           WHERE n.workspace_id=? AND NOT n.deleted ORDER BY n.id LIMIT ?""",
        (owner, ws, MAX_NOTES + 1),
    ).fetchall()


def _promote(service, db, dataset, device, epoch, uid):
    """Adopt each validated legacy native row exactly once alongside its new canonical Note."""
    owner = db.owner_user_id
    with parents._transaction(db) as conn:
        _scope(db, conn, dataset.dataset_id, device, epoch)
        ws = _workspace(db, conn, uid)["id"]
        inventory = conn.execute(
            """SELECT n.id,n.created_at,l.note_id FROM workspace_notes n LEFT JOIN research_quick_note_links l
               ON l.workspace_id=n.workspace_id AND l.native_note=n.id AND l.owner_id=?
               WHERE n.workspace_id=? AND NOT n.deleted LIMIT ?""",
            (owner, ws, MAX_NOTES + 1),
        ).fetchall()
    if len(inventory) > MAX_NOTES:
        raise BookmarkConflict
    _publish_native(
        service, db, dataset, ws, ((row, row["note_id"]) for row in inventory if row["note_id"] is not None)
    )
    if all(row["note_id"] is not None for row in inventory):
        return
    with _session(service, db, dataset, device, epoch, uid) as (conn, _, workspace, targets):
        ws = workspace["id"]
        existing = _native_rows(conn, owner, ws)
        if len(existing) > MAX_NOTES:
            raise BookmarkConflict
        if all(row["note_id"] is not None for row in existing):
            return
        links = []
        native = []
        namespace = None
        for row in existing:
            if row["note_id"] is not None:
                links.append(_resolve_link(service, db, conn, dataset, device, workspace, row, targets))
                continue
            if (
                not row["title"]
                or row["title"].strip() != row["title"]
                or not isinstance(row["content"], str)
                or conn.execute(
                    """SELECT 1 FROM note_clipper_workspace_placements WHERE workspace_id=? AND workspace_note_id=?""",
                    (ws, row["id"]),
                ).fetchone()
            ):
                raise BookmarkConflict
            try:
                tags = json.loads(row["keywords_json"])
                if not isinstance(tags, list):
                    raise ValueError
                if namespace is None:
                    namespace = _native_namespace(service, owner, dataset.dataset_id)
                uid = portable_origin(namespace, ws, row)
                if (
                    service.store.get_current_head(dataset.dataset_id, "notes.note", uid)
                    or conn.execute("SELECT 1 FROM notes WHERE id=?", (uid,)).fetchone()
                    or conn.execute(
                        "SELECT 1 FROM notes_purged_identities WHERE owner_user_id=? AND note_id=?", (owner, uid)
                    ).fetchone()
                ):
                    raise BookmarkConflict
                entry = validate_link({"note_id": uid, "tags": sorted(tags), "sources": [], "messages": []})
                _, size = canonical_payload_hash(
                    source_note_payload({"title": row["title"], "content": row["content"]})
                )
                if size > service.settings.max_envelope_payload_bytes:
                    raise ValueError
            except (ValueError, TypeError) as exc:
                raise BookmarkConflict from exc
            native.append((row, entry))
            links.append(entry)
        _record(links)
        for row, entry in native:
            db.note_store.add_note(
                row["title"],
                row["content"],
                note_id=entry["note_id"],
                conn=conn,
                semantic_dataset_id=dataset.dataset_id,
            )
            conn.execute(
                """INSERT INTO research_quick_note_links(owner_id,workspace_id,native_note,note_id,tags_json)
                   VALUES(?,?,?,?,?)""",
                (owner, ws, row["id"], entry["note_id"], json.dumps(entry["tags"])),
            )
            conn.execute(
                """UPDATE workspace_notes SET title='',content='',keywords_json='[]',version=version+1
                   WHERE id=? AND workspace_id=?""",
                (row["id"], ws),
            )
    _publish_native(service, db, dataset, ws, ((row, entry["note_id"]) for row, entry in native))


def _native_namespace(service, owner, dataset):
    ledger = _ledger(_bindings(owner)[dataset], service.store.db.backend.config.sqlite_path)
    return origin_namespace(ledger.key, owner, dataset)


def _publish_native(service, db, dataset, workspace, links):
    # Native promotion commits before publishing to a separate Notes journal. Only
    # its original native row can finish that publication after a lost checkpoint.
    namespace = None
    for row, note_id in links:
        head = service.store.get_current_head(dataset.dataset_id, "notes.note", note_id)
        if head is not None and head.apply_status not in ("pending", "failed"):
            continue
        if namespace is None:
            namespace = _native_namespace(service, db.owner_user_id, dataset.dataset_id)
        if portable_origin(namespace, workspace, row) != note_id:
            raise BookmarkConflict
        note = db.get_note_by_id(note_id)
        if note is None:
            raise BookmarkConflict
        try:
            result = capture_existing_note_head(
                service=service, note_db=db, dataset=dataset, user_id=db.owner_user_id, note=note
            )
        except SyncStoreError as exc:
            if str(exc) == "notes_first_link_source_changed":
                raise BookmarkConflict from exc
            raise
        if result not in ("projected", "captured"):
            raise BookmarkConflict


def _note_target(service, db, conn, dataset, note_id):
    row = db.note_store._locked_source_row(conn, note_id)
    head = service.store.get_current_head(dataset, "notes.note", note_id)
    state = service.store.get_object_state(dataset, "notes.note", note_id)
    if (
        not row
        or row["deleted"]
        or not head
        or not state
        or state.deleted
        or head.apply_status != "applied"
        or head.operation != "upsert"
        or head.status != "accepted"
        or state.latest_server_cursor != head.server_cursor
        or state.object_revision != row["version"]
        or state.object_hash != head.payload_hash
        or any(row[k] != head.payload.get(k) for k in ("content", "title", "conversation_id", "message_id"))
        or held_by_another_dataset(service.store, dataset_id=dataset, domain="notes.note", object_id=note_id)
    ):
        raise BookmarkConflict
    roots = purge._roots(service.store.db, None, dataset, note_id)
    witness = purge._row_witness(conn, db.owner_user_id, note_id)
    if not roots or not witness or not purge.matches_native_root(db, dataset, note_id, roots[0], witness):
        raise BookmarkConflict


@contextmanager
def _with_media(db, required):
    if not required:
        yield None
        return
    from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import managed_media_db_for_owner

    try:
        owner = int(db.owner_user_id)
    except (TypeError, ValueError) as exc:
        raise BookmarkConflict from exc
    with managed_media_db_for_owner(owner) as media, media_originals.owner_session(media, db.owner_user_id) as targets:
        yield targets


def _references(service, db, conn, dataset, device, ws, link, targets):
    for ref in link["sources"]:
        if targets is None or not media_originals.device_selected(
            targets, db.owner_user_id, dataset.dataset_id, device
        ):
            raise BookmarkConflict
        row = conn.execute(
            """SELECT l.media_uuid,s.media_id FROM research_source_devices d JOIN research_source_links l
               ON l.owner_id=d.owner_id JOIN workspace_sources s ON s.workspace_id=l.workspace_id AND s.id=l.native_source
               WHERE d.owner_id=? AND d.dataset_id=? AND d.device_id=? AND l.workspace_id=? AND l.portable_id=?""",
            (db.owner_user_id, dataset.dataset_id, device, ws, ref),
        ).fetchone()
        if (
            not row
            or sources._target(targets, db.owner_user_id, native_id=row["media_id"])[1]["media_uuid"]
            != row["media_uuid"]
        ):
            raise BookmarkConflict
    for ref in link["messages"]:
        domains = ("chat.message", "chat.conversation")
        actor = service._require_registered_device(db.owner_user_id, device)
        if not (
            set(domains) <= set(actor.capabilities.get("requested_domains", ()))
            and selected_for_device(dataset.metadata, device, domains)
        ):
            raise BookmarkConflict
        joined = conn.execute(
            """SELECT m.version AS mv,c.version AS cv,c.id AS cid FROM messages m JOIN conversations c
               ON c.id=m.conversation_id WHERE m.id=? AND c.workspace_id=? AND c.scope_type='workspace'
               AND c.client_id=? AND NOT m.deleted AND NOT c.deleted""",
            (ref, ws, db.owner_user_id),
        ).fetchone()
        if not joined:
            raise BookmarkConflict
        for domain, oid, version in (
            ("chat.message", ref, joined["mv"]),
            ("chat.conversation", joined["cid"], joined["cv"]),
        ):
            head = service.store.get_current_head(dataset.dataset_id, domain, oid)
            if (
                not head
                or head.apply_status != "applied"
                or head.operation == "tombstone"
                or head.object_revision != version
            ):
                raise BookmarkConflict
            if domain == "chat.message" and head.payload.get("conversation_id") != joined["cid"]:
                raise BookmarkConflict
            if domain == "chat.conversation" and (
                head.payload.get("scope_type") != "workspace" or head.payload.get("workspace_id") != ws
            ):
                raise BookmarkConflict


@contextmanager
def _session(service, db, dataset, device, epoch, uid, incoming=None):
    # Acquire the Media owner before the workspace owner, matching the source exchange.
    with parents._transaction(db) as conn:
        _scope(db, conn, dataset.dataset_id, device, epoch)
        ws = _workspace(db, conn, uid)
        needed = bool(
            conn.execute(
                """SELECT 1 FROM research_quick_note_links l JOIN workspace_notes n ON n.id=l.native_note
               AND n.workspace_id=l.workspace_id WHERE l.owner_id=? AND l.workspace_id=?
               AND NOT n.deleted AND l.sources_json<>'[]' LIMIT 1""",
                (db.owner_user_id, ws["id"]),
            ).fetchone()
        ) or any(link["sources"] for link in (incoming or {}).get("notes", []))
    with _with_media(db, needed) as targets, parents._transaction(db) as conn:
        scope = _scope(db, conn, dataset.dataset_id, device, epoch)
        scope.pop("selected")
        yield conn, scope, _workspace(db, conn, uid), targets


def _record(links):
    try:
        return validate_record({"v": 1, "notes": sorted(links, key=lambda item: item["note_id"])})
    except ValueError as exc:
        raise BookmarkConflict from exc


def _resolve_link(service, db, conn, dataset, device, ws, row, targets):
    if row["note_id"] is None or row["title"] or row["content"] or row["keywords_json"] != "[]":
        raise BookmarkConflict
    try:
        values = {k: json.loads(row[k + "_json"]) for k in ("tags", "sources", "messages")}
        if not all(isinstance(v, list) for v in values.values()):
            raise ValueError
        link = validate_link({"note_id": row["note_id"], **{k: sorted(v) for k, v in values.items()}})
    except (TypeError, ValueError) as exc:
        raise BookmarkConflict from exc
    _note_target(service, db, conn, dataset.dataset_id, link["note_id"])
    _references(service, db, conn, dataset, device, ws["id"], link, targets)
    return link


def _read(service, db, conn, dataset, device, uid, ws, targets, *, include_empty=False):
    rows = _native_rows(conn, db.owner_user_id, ws["id"])
    if len(rows) > MAX_NOTES:
        raise BookmarkConflict
    links = []
    for row in rows:
        links.append(_resolve_link(service, db, conn, dataset, device, ws, row, targets))
    if not (
        links
        or include_empty
        or conn.execute(
            "SELECT 1 FROM research_quick_note_heads WHERE owner_id=? AND portable_workspace=? LIMIT 1",
            (db.owner_user_id, uid),
        ).fetchone()
    ):
        return None
    record = _record(links)
    head = fingerprint([FEATURE, ws["quick_note_revision"], record])
    conn.execute(
        "INSERT INTO research_quick_note_heads(owner_id,portable_workspace,head) VALUES(?,?,?) ON CONFLICT DO NOTHING",
        (db.owner_user_id, uid, head),
    )
    return {"id": uid, "head": head, "record": record}


def _cursor(scope, lower, upper):
    return f"{fingerprint([FEATURE, scope, lower, upper])}.{lower}.{upper}"


def scan(service, db, dataset, device, epoch, after, limit):
    if not 1 <= limit <= 100:
        raise ValueError("Invalid page size")
    with parents._transaction(db) as conn:
        scope = _scope(db, conn, dataset.dataset_id, device, epoch)
        scope.pop("selected")
        if after is None:
            lower = 0
            upper = conn.execute(
                "SELECT COALESCE(MAX(scan_id),0) AS n FROM owned_workspace_items WHERE owner_id=?", (db.owner_user_id,)
            ).fetchone()["n"]
        else:
            _, low, high = after.split(".")
            lower, upper = int(low), int(high)
            if not 0 < lower <= upper < 2**63 or _cursor(scope, lower, upper) != after:
                raise ValueError("Invalid Quick Notes scan cursor")
        parents_page = conn.execute(
            f"""SELECT i.scan_id,i.portable_id FROM owned_workspace_items i WHERE i.owner_id=? AND i.scan_id>? AND i.scan_id<=?
                AND (EXISTS(SELECT 1 FROM workspaces w WHERE w.id=i.native_id AND {parents._ELIGIBLE})
                 OR EXISTS(SELECT 1 FROM research_quick_note_heads h WHERE h.owner_id=i.owner_id AND h.portable_workspace=i.portable_id))
                ORDER BY i.scan_id LIMIT ?""",  # nosec B608
            (db.owner_user_id, lower, upper, limit + 1),
        ).fetchall()
    items, held, used, last, following = [], [], 0, lower, None
    for index, parent in enumerate(parents_page):
        if index == limit:
            following = _cursor(scope, last, upper)
            break
        uid = parent["portable_id"]
        try:
            _promote(service, db, dataset, device, epoch, uid)
            with _session(service, db, dataset, device, epoch, uid) as (conn, _, ws, targets):
                item = _read(service, db, conn, dataset, device, uid, ws, targets)
        except BookmarkConflict:
            held.append(uid)
        else:
            if item:
                size = len(encoded(item))
                if used and used + size > MAX_BYTES:
                    following = _cursor(scope, last, upper)
                    break
                items.append(item)
                used += size
        last = parent["scan_id"]
    return {**scope, "items": items, "next": following, "held": len(held), "held_ids": held}


def ancestry(service, db, dataset, device, epoch, uid, head, ancestor):
    canonical_id(uid)
    with _session(service, db, dataset, device, epoch, uid) as (conn, scope, ws, targets):
        current = _read(service, db, conn, dataset, device, uid, ws, targets)
        if not current or current["head"] != head:
            raise BookmarkConflict
        found = bool(
            conn.execute(
                "SELECT 1 FROM research_quick_note_heads WHERE owner_id=? AND portable_workspace=? AND head=?",
                (db.owner_user_id, uid, ancestor),
            ).fetchone()
        )
        return {**scope, "id": uid, "head": head, "ancestor": ancestor, "descends": found}


def _apply(db, conn, ws, before, after):
    owner = db.owner_user_id
    old = {link["note_id"]: link for link in before}
    new = {link["note_id"]: link for link in after}
    for uid in old.keys() - new.keys():
        conn.execute(
            """UPDATE workspace_notes SET deleted=TRUE,title='',content='',keywords_json='[]',version=version+1,last_modified=?
               WHERE workspace_id=? AND id=(SELECT native_note FROM research_quick_note_links
                 WHERE owner_id=? AND workspace_id=? AND note_id=?) AND NOT deleted""",
            (db.ctx.utc_now_iso(), ws, owner, ws, uid),
        )
    for uid, link in new.items():
        if old.get(uid) == link:
            continue
        row = conn.execute(
            "SELECT native_note FROM research_quick_note_links WHERE owner_id=? AND workspace_id=? AND note_id=?",
            (owner, ws, uid),
        ).fetchone()
        if uid in old:
            research_quick_note_tags.propagate(
                conn,
                owner,
                uid,
                workspace_id=ws,
                previous=old[uid]["tags"],
                updated=link["tags"],
                now=db.ctx.utc_now_iso(),
            )
        else:
            research_quick_note_tags.initial_tags(conn, owner, uid, link["tags"])
        fields = tuple(json.dumps(link[k], ensure_ascii=False) for k in ("tags", "sources", "messages"))
        if row:
            conn.execute(
                """UPDATE workspace_notes SET deleted=FALSE,version=version+1,last_modified=?
                   WHERE id=? AND workspace_id=?""",
                (db.ctx.utc_now_iso(), row["native_note"], ws),
            )
            conn.execute(
                """UPDATE research_quick_note_links SET tags_json=?,sources_json=?,messages_json=?
                   WHERE owner_id=? AND workspace_id=? AND note_id=?""",
                (*fields, owner, ws, uid),
            )
        else:
            native = db.workspace_store.add_workspace_note(ws, {})
            conn.execute(
                """INSERT INTO research_quick_note_links(owner_id,workspace_id,native_note,note_id,tags_json,sources_json,messages_json)
                   VALUES(?,?,?,?,?,?,?)""",
                (owner, ws, native["id"], uid, *fields),
            )


def put(service, db, dataset, device, epoch, uid, mutation, expected_head, record):
    canonical_id(uid)
    canonical_id(mutation)
    validate_record(record)
    intent = fingerprint([epoch, uid, expected_head, record])
    with _session(service, db, dataset, device, epoch, uid, record) as (conn, scope, ws, targets):
        key = (db.owner_user_id, dataset.dataset_id, device, mutation)
        # Never replay a stale reference after its original Note has been purged or replaced.
        for link in record["notes"]:
            _note_target(service, db, conn, dataset.dataset_id, link["note_id"])
            _references(service, db, conn, dataset, device, ws["id"], link, targets)
        done = conn.execute(
            "SELECT request_hash,accepted_head FROM research_quick_note_receipts WHERE owner_id=? AND dataset_id=? AND device_id=? AND mutation_id=?",
            key,
        ).fetchone()
        if done:
            if done["request_hash"] != intent:
                raise BookmarkConflict
            return {**scope, "id": uid, "head": done["accepted_head"], "record": record}
        current = _read(service, db, conn, dataset, device, uid, ws, targets)
        if expected_head != (current["head"] if current else None):
            raise BookmarkConflict
        _apply(db, conn, ws["id"], current["record"]["notes"] if current else [], record["notes"])
        saved = _read(service, db, conn, dataset, device, uid, _workspace(db, conn, uid), targets, include_empty=True)
        if saved["record"] != record:
            raise BookmarkConflict
        conn.execute(
            """INSERT INTO research_quick_note_receipts(owner_id,dataset_id,device_id,mutation_id,request_hash,accepted_head)
               VALUES(?,?,?,?,?,?)""",
            (*key, intent, saved["head"]),
        )
        return {**scope, **saved}
