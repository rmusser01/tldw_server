"""Owner-locked native workspace text histories, conditional edits and Quick Note evidence."""

from __future__ import annotations

import json
from graphlib import TopologicalSorter

from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import BookmarkConflict, BookmarkSelectionError
from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as parents
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError, InputError
from tldw_Server_API.app.core.Sync_Contracts.research_chat import (
    FEATURE,
    MAX_BYTES,
    MAX_MESSAGES,
    encoded,
    fingerprint,
    portable_id,
    timestamp,
    validate_record,
)


def _scope(db, conn, dataset, device, epoch, *, enroll=False, require=True):
    scope, _ = parents._scope(db, conn, dataset, device, epoch, lock=True)
    key = (db.owner_user_id, dataset, device)
    if enroll:
        conn.execute(
            """INSERT INTO research_chat_devices(owner_id,dataset_id,device_id) VALUES(?,?,?)
               ON CONFLICT DO NOTHING""",
            key,
        )
    selected = (
        conn.execute(
            "SELECT 1 FROM research_chat_devices WHERE owner_id=? AND dataset_id=? AND device_id=?",
            key,
        ).fetchone()
        is not None
    )
    if require and not selected:
        raise BookmarkSelectionError
    return {**scope, "selected": selected}


def selection(db: CharactersRAGDB, dataset: str, device: str, *, enable_epoch: str | None = None) -> dict:
    """Require parent enrollment before independently selecting workspace histories."""
    with parents._transaction(db) as conn:
        return _scope(db, conn, dataset, device, enable_epoch, enroll=enable_epoch is not None, require=False)


def _workspace(db, conn, workspace):
    postgres = db.backend_type == BackendType.POSTGRESQL
    tenant = " AND w.client_id=i.owner_id" if postgres else ""
    lock = " FOR UPDATE OF w" if postgres else ""
    row = conn.execute(
        f"""SELECT w.id FROM owned_workspace_items i JOIN workspaces w ON w.id=i.native_id {tenant}
            WHERE i.owner_id=? AND i.portable_id=? AND {parents._ELIGIBLE}{lock}""",  # nosec B608
        (db.owner_user_id, workspace),
    ).fetchone()
    if not row:
        raise BookmarkConflict
    return row["id"]


def _reserve(db, conn, cid=None):
    """Assign stable page positions without reading private message data."""
    tenant = " AND w.client_id=i.owner_id" if db.backend_type == BackendType.POSTGRESQL else ""
    single = " AND c.id=?" if cid is not None else ""
    conn.execute(
        f"""INSERT INTO research_chat_items(owner_id,conversation_id,portable_workspace,incarnation)
            SELECT i.owner_id,c.id,i.portable_id,c.source_incarnation_id
            FROM owned_workspace_items i JOIN workspaces w ON w.id=i.native_id {tenant}
            JOIN conversations c ON c.workspace_id=w.id AND c.client_id=i.owner_id
            WHERE i.owner_id=? AND c.scope_type='workspace' AND {parents._ELIGIBLE} {single}
            AND NOT EXISTS(SELECT 1 FROM research_chat_items r WHERE r.owner_id=i.owner_id AND r.conversation_id=c.id)
            ORDER BY c.id ON CONFLICT(owner_id,conversation_id) DO NOTHING""",  # nosec B608
        (db.owner_user_id,) if cid is None else (db.owner_user_id, cid),
    )


def _messages(db, conn, cid):
    # Bound the entire fetch before reading text into Python. Native writes serialize
    # on the conversation row, including metadata, attachments and history changes.
    size = "octet_length({})" if db.backend_type == BackendType.POSTGRESQL else "length(CAST({} AS BLOB))"
    fields = (
        "m.id",
        "m.parent_message_id",
        "m.sender",
        "m.content",
        "m.history_admission_json",
        "meta.tool_calls_json",
        "meta.extra_json",
    )
    total = "+".join("COALESCE(" + size.format(field) + ",0)" for field in fields)
    bounds = conn.execute(
        f"""SELECT COUNT(*) AS n,SUM({total}) AS bytes_used FROM messages m
            LEFT JOIN message_metadata meta ON meta.message_id=m.id WHERE m.conversation_id=?""",  # nosec B608
        (cid,),
    ).fetchone()
    if bounds["n"] > MAX_MESSAGES or (bounds["bytes_used"] or 0) > MAX_BYTES:
        raise BookmarkConflict
    rows = conn.execute(
        """SELECT m.id,m.parent_message_id,m.sender,m.timestamp,m.version,m.deleted,
                  CASE WHEN m.deleted THEN '' ELSE m.content END AS content,
                  m.history_admission_json, meta.tool_calls_json,meta.extra_json,
                  (m.image_data IS NOT NULL OR m.image_mime_type IS NOT NULL
                   OR EXISTS(SELECT 1 FROM message_images i WHERE i.message_id=m.id)
                   OR EXISTS(SELECT 1 FROM message_files f WHERE f.message_id=m.id)) AS has_assets
           FROM messages m LEFT JOIN message_metadata meta ON meta.message_id=m.id
           WHERE m.conversation_id=?""",
        (cid,),
    ).fetchall()
    messages, versions = [], {}
    for row in rows:
        authority = json.loads(row["history_admission_json"] or "{}")
        if (
            not isinstance(authority, dict)
            or authority.get("settled", True) is not True
            or row["has_assets"]
            or json.loads(row["tool_calls_json"] or "null")
            or json.loads(row["extra_json"] or "{}") not in ({}, None)
            or not isinstance(row["sender"], str)
            or row["sender"].casefold() in {"tool", "function"}
        ):
            raise BookmarkConflict
        messages.append(
            {
                "id": row["id"],
                "parent_message_id": row["parent_message_id"],
                "sender": row["sender"],
                "timestamp": timestamp(row["timestamp"]),
                "content": row["content"],
                "deleted": bool(row["deleted"]),
            }
        )
        versions[row["id"]] = row["version"]
    messages.sort(key=lambda msg: (msg["timestamp"], msg["id"]))
    return messages, versions


def _read(db, conn, link, ws):
    """Read the original native incarnation only. Keep local startup and execution state private."""
    # Only backend-specific SQL constants are interpolated, including the
    # byte count that keeps oversized native titles outside the projection.
    postgres = db.backend_type == BackendType.POSTGRESQL
    size = "octet_length(c.title)" if postgres else "length(CAST(c.title AS BLOB))"
    lock = " FOR UPDATE OF c" if postgres else ""
    cid = link["conversation_id"]
    row = conn.execute(
        f"""SELECT c.id,c.title,c.state,c.created_at,c.deleted,c.version,c.history_version,c.scope_epoch,
                  (c.parent_conversation_id IS NOT NULL OR c.forked_from_message_id IS NOT NULL
                   OR c.required_projection_version IS NOT NULL OR c.native_bundle_json IS NOT NULL
                   OR c.native_creation_operation_kind IS NOT NULL OR c.native_creation_operation_id IS NOT NULL
                   OR EXISTS(SELECT 1 FROM document_chat_links d WHERE d.conversation_id=c.id)
                   OR EXISTS(SELECT 1 FROM conversation_history_projections p WHERE p.conversation_id=c.id)) AS unsupported
           FROM conversations c WHERE c.id=? AND c.client_id=? AND c.scope_type='workspace'
             AND c.workspace_id=? AND c.source_incarnation_id=?
             AND COALESCE({size},0)<=? {lock}""",  # nosec B608
        (cid, db.owner_user_id, ws, link["incarnation"], MAX_BYTES),
    ).fetchone()
    if not row or row["unsupported"]:
        raise BookmarkConflict
    try:
        uid = portable_id(cid)
        if link["portable_id"] not in (None, uid):
            raise BookmarkConflict
        deleted = bool(row["deleted"])
        messages, versions = ([], {}) if deleted else _messages(db, conn, cid)
        record = validate_record(
            {
                "v": 1,
                "id": cid,
                "workspace_id": link["portable_workspace"],
                "created_at": timestamp(row["created_at"]),
                "title": None if deleted else row["title"],
                "state": None if deleted else row["state"],
                "deleted": deleted,
                "messages": messages,
            }
        )
    except (TypeError, ValueError, RecursionError) as exc:
        raise BookmarkConflict from exc
    head = fingerprint(
        [link["incarnation"], row["scope_epoch"], row["version"], row["history_version"], versions, record]
    )
    return {"id": uid, "head": head, "record": record}, row["version"], versions


def _observe(conn, owner, dataset, device, item):
    cid = item["record"]["id"]
    conn.execute(
        """UPDATE research_chat_items SET portable_id=?
           WHERE owner_id=? AND conversation_id=? AND portable_id IS NULL""",
        (item["id"], owner, cid),
    )
    conn.execute(
        """INSERT INTO research_chat_heads(owner_id,dataset_id,device_id,portable_id,head)
           VALUES(?,?,?,?,?) ON CONFLICT DO NOTHING""",
        (owner, dataset, device, item["id"], item["head"]),
    )


def _seen(conn, owner, dataset, device, uid, head):
    return (
        conn.execute(
            """SELECT 1 FROM research_chat_heads WHERE owner_id=? AND dataset_id=? AND device_id=?
           AND portable_id=? AND head=?""",
            (owner, dataset, device, uid, head),
        ).fetchone()
        is not None
    )


def _cursor(scope, lower, upper):
    return f"{fingerprint([FEATURE, scope, lower, upper])}.{lower}.{upper}"


def scan(db: CharactersRAGDB, dataset: str, device: str, epoch: str, after: str | None, limit: int) -> dict:
    """Return complete histories up to a stable high-water mark and page byte budget."""
    if not 1 <= limit <= 100:
        raise ValueError("Invalid Research Chat page size")
    with parents._transaction(db) as conn:
        scope = _scope(db, conn, dataset, device, epoch)
        owner = db.owner_user_id
        if after is None:
            _reserve(db, conn)
            lower = 0
            upper = conn.execute(
                "SELECT COALESCE(MAX(scan_id),0) AS n FROM research_chat_items WHERE owner_id=?",
                (owner,),
            ).fetchone()["n"]
        else:
            _, low, high = after.split(".")
            lower, upper = int(low), int(high)
            if not 0 < lower <= upper < 2**63 or _cursor(scope, lower, upper) != after:
                raise ValueError("Invalid Research Chat cursor")
        rows = conn.execute(
            """SELECT * FROM research_chat_items WHERE owner_id=? AND scan_id>? AND scan_id<=?
               ORDER BY scan_id LIMIT ?""",
            (owner, lower, upper, limit + 1),
        ).fetchall()
        items, held, last, used = [], 0, lower, 0
        following = None
        for index, link in enumerate(rows):
            if index == limit:
                following = _cursor(scope, last, upper)
                break
            try:
                ws = _workspace(db, conn, link["portable_workspace"])
                item, _, _ = _read(db, conn, link, ws)
            except BookmarkConflict:
                held += 1
            else:
                size = len(encoded(item))
                if used and used + size > MAX_BYTES:
                    following = _cursor(scope, last, upper)
                    break
                used += size
                _observe(conn, owner, dataset, device, item)
                items.append(item)
            last = link["scan_id"]
        return {**scope, "items": items, "held": held, "next": following}


def ancestry(db: CharactersRAGDB, dataset: str, device: str, epoch: str, uid: str, head: str, ancestor: str) -> dict:
    """Prove this device has observed the ancestor in this native incarnation."""
    parents._uuid(uid)
    with parents._transaction(db) as conn:
        scope = _scope(db, conn, dataset, device, epoch)
        link = conn.execute(
            "SELECT * FROM research_chat_items WHERE owner_id=? AND portable_id=?",
            (db.owner_user_id, uid),
        ).fetchone()
        if not link:
            raise BookmarkConflict
        ws = _workspace(db, conn, link["portable_workspace"])
        current, _, _ = _read(db, conn, link, ws)
        if head != current["head"]:
            raise BookmarkConflict
        found = _seen(conn, db.owner_user_id, dataset, device, uid, ancestor)
        return {**scope, "id": uid, "head": head, "ancestor": ancestor, "descends": found}


def require_message(
    db: CharactersRAGDB, conn, dataset_id: str, device: str, workspace_id: str, message_id: str
) -> None:
    """Check Quick Note provenance inside its existing owner transaction."""
    try:
        _scope(db, conn, dataset_id, device, None)
    except BookmarkSelectionError as exc:
        raise BookmarkConflict from exc
    link = conn.execute(
        """SELECT r.* FROM research_chat_items r JOIN messages m ON m.conversation_id=r.conversation_id
           WHERE r.owner_id=? AND m.id=? AND NOT m.deleted""",
        (db.owner_user_id, message_id),
    ).fetchone()
    if not link or workspace_id != _workspace(db, conn, link["portable_workspace"]):
        raise BookmarkConflict
    item, _, _ = _read(db, conn, link, workspace_id)
    if not _seen(conn, db.owner_user_id, dataset_id, device, item["id"], item["head"]) or not any(
        m["id"] == message_id and not m["deleted"] for m in item["record"]["messages"]
    ):
        raise BookmarkConflict


def _apply_messages(db, conn, cid, before, versions, messages):
    """Install a validated graph, preserving even redacted parents and equal-time edges."""
    previous = {m["id"]: m for m in before}
    desired = {m["id"]: m for m in messages}
    if not previous.keys() <= desired.keys():
        raise BookmarkConflict
    for mid, old in previous.items():
        new = desired[mid]
        if any(old[field] != new[field] for field in ("parent_message_id", "sender", "timestamp")):
            raise BookmarkConflict
        if old == new:
            continue
        if old["deleted"]:
            raise BookmarkConflict
        if new["deleted"]:
            db.soft_delete_message(mid, versions[mid], conn=conn)
        else:
            db.update_message(mid, {"content": new["content"]}, versions[mid], conn=conn)
    if len(previous) == len(desired):
        return
    # Native add_message requires a live parent and a non-empty body. First link
    # can legitimately include an already deleted parent, so insert the validated
    # text rows in dependency order and advance the native history fence once.
    graph = TopologicalSorter()
    for m in messages:
        parent = m["parent_message_id"]
        graph.add(m["id"], *([parent] if parent else []))
    now = db.ctx.utc_now_iso()
    for mid in graph.static_order():
        if mid in previous:
            continue
        m = desired[mid]
        if m["sender"].casefold() in {"tool", "function"}:
            raise BookmarkConflict
        saved = conn.execute(
            """INSERT INTO messages(id,conversation_id,parent_message_id,sender,content,timestamp,
               last_modified,client_id,version,deleted) VALUES(?,?,?,?,?,?,?,?,1,?) ON CONFLICT(id) DO NOTHING""",
            (
                mid,
                cid,
                m["parent_message_id"],
                m["sender"],
                m["content"],
                m["timestamp"],
                now,
                db.owner_user_id,
                m["deleted"],
            ),
        )
        if saved.rowcount != 1:
            raise BookmarkConflict
    db.message_store._advance_history_version(conn, cid)


def _apply(db, conn, dataset, device, uid, expected_head, record):
    owner = db.owner_user_id
    cid, workspace = record["id"], record["workspace_id"]
    ws = _workspace(db, conn, workspace)
    key = (owner, cid)
    query = "SELECT * FROM research_chat_items WHERE owner_id=? AND conversation_id=?"
    link = conn.execute(query, key).fetchone()
    if not link:
        if (
            expected_head is not None
            or record["deleted"]
            or conn.execute(
                "SELECT 1 FROM conversations WHERE id=?",
                (cid,),
            ).fetchone()
        ):
            raise BookmarkConflict
        db.add_conversation(
            {
                "id": cid,
                "scope_type": "workspace",
                "workspace_id": ws,
                "title": record["title"],
                "state": record["state"],
                "client_id": owner,
            },
            conn=conn,
        )
        # The ordinary create path assigns the current time. Preserve the
        # originating timestamp only on a newly admitted row in this transaction.
        conn.execute(
            "UPDATE conversations SET created_at=? WHERE id=? AND client_id=?", (record["created_at"], cid, owner)
        )
        _reserve(db, conn, cid)
        link = conn.execute(query, key).fetchone()
        if not link:
            raise BookmarkConflict
        _apply_messages(db, conn, cid, [], {}, record["messages"])
    else:
        if link["portable_workspace"] != workspace or not _seen(conn, owner, dataset, device, uid, expected_head):
            raise BookmarkConflict
        current, version, versions = _read(db, conn, link, ws)
        before = current["record"]
        if expected_head != current["head"] or before["created_at"] != record["created_at"]:
            raise BookmarkConflict
        if before["deleted"]:
            if not record["deleted"]:
                raise BookmarkConflict
        elif record["deleted"]:
            db.soft_delete_conversation(cid, version)
        else:
            changes = {k: record[k] for k in ("title", "state") if before[k] != record[k]}
            if changes:
                db.update_conversation(cid, changes, version)
            _apply_messages(db, conn, cid, before["messages"], versions, record["messages"])
    item, _, _ = _read(db, conn, link, ws)
    if item["record"] != record:
        raise BookmarkConflict
    return item


def put(
    db: CharactersRAGDB,
    dataset: str,
    device: str,
    epoch: str,
    uid: str,
    mutation: str,
    expected_head: str | None,
    record: dict,
) -> dict:
    """Commit one conditional history with its exact retry receipt in the native database."""
    parents._uuid(uid)
    parents._uuid(mutation)
    validate_record(record)
    if portable_id(record["id"]) != uid:
        raise BookmarkConflict
    intent = fingerprint([epoch, uid, expected_head, record])
    with parents._transaction(db) as conn:
        scope = _scope(db, conn, dataset, device, epoch)
        key = (db.owner_user_id, dataset, device, mutation)
        done = conn.execute(
            """SELECT request_hash,accepted_head FROM research_chat_receipts
               WHERE owner_id=? AND dataset_id=? AND device_id=? AND mutation_id=?""",
            key,
        ).fetchone()
        if done:
            if done["request_hash"] != intent:
                raise BookmarkConflict
            return {**scope, "id": uid, "head": done["accepted_head"], "record": record}
        try:
            item = _apply(db, conn, dataset, device, uid, expected_head, record)
        except (ConflictError, InputError) as exc:
            raise BookmarkConflict from exc
        _observe(conn, db.owner_user_id, dataset, device, item)
        conn.execute(
            """INSERT INTO research_chat_receipts(owner_id,dataset_id,device_id,mutation_id,request_hash,accepted_head)
               VALUES(?,?,?,?,?,?)""",
            (*key, intent, item["head"]),
        )
        return {**scope, **item}
