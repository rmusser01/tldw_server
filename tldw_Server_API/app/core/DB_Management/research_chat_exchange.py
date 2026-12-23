"""Owner-locked native workspace histories, conditional edits and Quick Note evidence."""

from __future__ import annotations

import json
from graphlib import TopologicalSorter

from loguru import logger

from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as parents
from tldw_Server_API.app.core.DB_Management import research_chat_files as files
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    ConflictError,
    InputError,
    KeywordPublicationCommittedCleanupError,
)
from tldw_Server_API.app.core.DB_Management.reading_bookmark_store import BookmarkConflict, BookmarkSelectionError
from tldw_Server_API.app.core.Sync_Contracts.chat_files import MAX_TOTAL_BYTES
from tldw_Server_API.app.core.Sync_Contracts.research_chat import (
    DETAILS_FEATURE,
    FEATURE,
    MAX_BYTES,
    MAX_MESSAGES,
    encoded,
    fingerprint,
    portable_id,
    timestamp,
    validate_record,
    version,
)
from tldw_Server_API.app.core.Utils.generation_metadata import GENERATION_METADATA_KEYS, validate_generation_metadata


def _scope(db, conn, dataset, device, epoch, *, enroll=False, require=True, details=False) -> dict:
    scope, _ = parents._scope(db, conn, dataset, device, epoch, lock=True)
    key = (db.owner_user_id, dataset, device)
    if enroll and not details:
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
    if details:
        if not selected:
            raise BookmarkSelectionError
        if enroll:
            conn.execute(
                """INSERT INTO research_chat_detail_devices(owner_id,dataset_id,device_id) VALUES(?,?,?)
                   ON CONFLICT DO NOTHING""",
                key,
            )
        selected = _details_selected(conn, key)
    if require and not selected:
        raise BookmarkSelectionError
    return {**scope, "selected": selected}


def _details_selected(conn, key):
    return (
        conn.execute(
            "SELECT 1 FROM research_chat_detail_devices WHERE owner_id=? AND dataset_id=? AND device_id=?",
            key,
        ).fetchone()
        is not None
    )


def selection(
    db: CharactersRAGDB, dataset: str, device: str, *, enable_epoch: str | None = None, details: bool = False
) -> dict:
    """Require parent enrollment before independently selecting workspace histories."""
    with parents._transaction(db) as conn:
        return _scope(
            db, conn, dataset, device, enable_epoch, enroll=enable_epoch is not None, require=False, details=details
        )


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


def _capture_metadata(db, conn, workspace, message, calls, extra):
    """Project only recorded sidecars and keep execution and local generation state private."""
    from ..Utils.sync_wire.research_chat_tools import capture_tools
    from .research_chat_citations import capture_citations

    role = message["sender"].casefold()
    for field in ("sender_role", "sender_name"):
        sender = extra.pop(field, role)
        if not isinstance(sender, str) or sender.casefold() != role:
            raise BookmarkConflict
    images = sum(1 for d in message.get("attachments", ()) if d["mime_type"].startswith("image/"))
    if "image_details" in extra:
        options = extra.pop("image_details")
        if (
            not isinstance(options, list)
            or len(options) != images
            or any(x not in ("low", "high", "auto") for x in options)
        ):
            raise BookmarkConflict
    if extra.get("content_placeholder_reason") == "image_attachment":
        if not images or role != "user":
            raise BookmarkConflict
        extra.pop("content_placeholder_reason")
    generation = validate_generation_metadata({k: extra.pop(k) for k in GENERATION_METADATA_KEYS if k in extra})
    if generation.get("generation_status", "complete") != "complete":
        raise BookmarkConflict
    tools = capture_tools(calls, extra)
    if tools is not None:
        message["tools"] = tools
    citations = capture_citations(db, conn, workspace, extra)
    if citations is not None:
        message["citations"] = citations
    if extra:
        raise BookmarkConflict


def _messages(db, conn, cid, workspace, details):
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
    total_files = 0
    for row in rows:
        authority = json.loads(row["history_admission_json"] or "{}")
        if (
            not isinstance(authority, dict)
            or authority.get("settled", True) is not True
            or not isinstance(row["sender"], str)
        ):
            raise BookmarkConflict
        message = {
            "id": row["id"],
            "parent_message_id": row["parent_message_id"],
            "sender": row["sender"],
            "timestamp": timestamp(row["timestamp"]),
            "content": row["content"],
            "deleted": bool(row["deleted"]),
        }
        if not message["deleted"]:
            calls = json.loads(row["tool_calls_json"] or "null")
            extra = json.loads(row["extra_json"] or "{}")
            if extra is None:
                extra = {}
            if not isinstance(extra, dict) or (calls is not None and not isinstance(calls, list)):
                raise BookmarkConflict
            if not details and (
                row["has_assets"] or calls or extra or row["sender"].casefold() in {"tool", "function"}
            ):
                raise BookmarkConflict
            if row["has_assets"]:
                attachments = files.capture(conn, workspace, cid, row["id"])
                total_files += sum(d["size_bytes"] for d in attachments)
                if total_files > MAX_TOTAL_BYTES:
                    raise BookmarkConflict
                message["attachments"] = attachments
                # Legacy image-only turns can have a NULL native text column.
                if message["content"] is None:
                    message["content"] = ""
            if calls or extra:
                _capture_metadata(db, conn, workspace, message, calls or None, extra)
            if row["sender"].casefold() in {"tool", "function"} and "tools" not in message:
                raise BookmarkConflict
        messages.append(message)
        versions[row["id"]] = row["version"]
    messages.sort(key=lambda msg: (msg["timestamp"], msg["id"]))
    return messages, versions


def _read(db, conn, link, ws, *, details=False):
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
        messages, versions = ([], {}) if deleted else _messages(db, conn, cid, link["portable_workspace"], details)
        record = validate_record(
            {
                "v": version(messages),
                "id": cid,
                "workspace_id": link["portable_workspace"],
                "created_at": timestamp(row["created_at"]),
                "title": None if deleted else row["title"],
                "state": None if deleted else row["state"],
                "deleted": deleted,
                "messages": messages,
            },
            details=details,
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


def _cursor(scope, lower, upper, details):
    return f"{fingerprint([DETAILS_FEATURE if details else FEATURE, scope, lower, upper])}.{lower}.{upper}"


def scan(
    db: CharactersRAGDB, dataset: str, device: str, epoch: str, after: str | None, limit: int, *, details: bool = False
) -> dict:
    """Return complete histories up to a stable high-water mark and page byte budget."""
    if not 1 <= limit <= 100:
        raise ValueError("Invalid Research Chat page size")
    with parents._transaction(db) as conn:
        scope = _scope(db, conn, dataset, device, epoch, details=details)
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
            if not 0 < lower <= upper < 2**63 or _cursor(scope, lower, upper, details) != after:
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
                following = _cursor(scope, last, upper, details)
                break
            try:
                ws = parents._workspace(db, conn, link["portable_workspace"])
                item, _, _ = _read(db, conn, link, ws, details=details)
            except BookmarkConflict:
                held += 1
            else:
                size = len(encoded(item))
                if used and used + size > MAX_BYTES:
                    following = _cursor(scope, last, upper, details)
                    break
                used += size
                _observe(conn, owner, dataset, device, item)
                items.append(item)
            last = link["scan_id"]
        return {**scope, "items": items, "held": held, "next": following}


def ancestry(
    db: CharactersRAGDB,
    dataset: str,
    device: str,
    epoch: str,
    uid: str,
    head: str,
    ancestor: str,
    *,
    details: bool = False,
) -> dict:
    """Prove this device has observed the ancestor in this native incarnation."""
    parents._uuid(uid)
    with parents._transaction(db) as conn:
        scope = _scope(db, conn, dataset, device, epoch, details=details)
        link = conn.execute(
            "SELECT * FROM research_chat_items WHERE owner_id=? AND portable_id=?",
            (db.owner_user_id, uid),
        ).fetchone()
        if not link:
            raise BookmarkConflict
        ws = parents._workspace(db, conn, link["portable_workspace"])
        current, _, _ = _read(db, conn, link, ws, details=details)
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
    if not link or workspace_id != parents._workspace(db, conn, link["portable_workspace"]):
        raise BookmarkConflict
    item, _, _ = _read(
        db, conn, link, workspace_id, details=_details_selected(conn, (db.owner_user_id, dataset_id, device))
    )
    if not _seen(conn, db.owner_user_id, dataset_id, device, item["id"], item["head"]) or not any(
        m["id"] == message_id and not m["deleted"] for m in item["record"]["messages"]
    ):
        raise BookmarkConflict


def _install_metadata(db, conn, workspace, old, message):
    """Replace portable fields only. Keep native sender and generation details on edits."""
    from ..Utils.sync_wire.research_chat_tools import capture_tools, restore_tools
    from .research_chat_citations import restore_citations

    mid = message["id"]
    previous = (db.get_message_metadata(mid, conn=conn) or {}) if old else {}
    extra = previous.get("extra") or {}
    capture_tools(previous.get("tool_calls"), extra)
    extra.pop("workspace_rag_sources_v1", None)
    if old.get("attachments") != message.get("attachments"):
        extra.pop("image_details", None)
        if extra.get("content_placeholder_reason") == "image_attachment":
            extra.pop("content_placeholder_reason")
    calls = restore_tools(message.get("tools"), extra)
    if "citations" in message:
        restore_citations(db, conn, workspace, message["citations"], extra)
    if not db.add_message_metadata(mid, calls, extra or None, conn=conn):
        raise BookmarkConflict


def _apply_messages(db, conn, before, versions, record, key, epoch, expected_head):
    """Install a validated graph and its original files in one native transaction."""
    cid, workspace, messages = record["id"], record["workspace_id"], record["messages"]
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
    # Native add_message requires a live parent and a non-empty body. First link
    # can legitimately include an already deleted parent, so insert the validated
    # text rows in dependency order and advance the native history fence once.
    graph: TopologicalSorter[str] = TopologicalSorter()
    for m in messages:
        parent = m["parent_message_id"]
        graph.add(m["id"], *([parent] if parent else []))
    now = db.ctx.utc_now_iso()
    for mid in graph.static_order():
        if mid in previous:
            continue
        m = desired[mid]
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
                int(m["deleted"]) if db.backend_type == BackendType.SQLITE else m["deleted"],
            ),
        )
        if saved.rowcount != 1:
            raise BookmarkConflict
    if len(previous) != len(desired):
        db.message_store._advance_history_version(conn, cid)
    for mid, message in desired.items():
        old = previous.get(mid, {})
        if message["deleted"] or old == message:
            continue
        if message["sender"].casefold() in {"tool", "function"} and "tools" not in message:
            raise BookmarkConflict
        changed_files = old.get("attachments") != message.get("attachments")
        if changed_files:
            originals = files.consume(conn, key, epoch, workspace, cid, message, expected_head)
            files.install(db, conn, mid, originals)
        if any(old.get(k) != message.get(k) for k in ("tools", "citations")) or (
            old and changed_files and db.get_message_metadata(mid, conn=conn)
        ):
            _install_metadata(db, conn, workspace, old, message)


def _apply(db, conn, receipt_key, epoch, uid, expected_head, record, details):
    owner, dataset, device, _ = receipt_key
    cid, workspace = record["id"], record["workspace_id"]
    ws = parents._workspace(db, conn, workspace)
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
        _apply_messages(db, conn, [], {}, record, receipt_key, epoch, expected_head)
    else:
        if link["portable_workspace"] != workspace or not _seen(conn, owner, dataset, device, uid, expected_head):
            raise BookmarkConflict
        current, version, versions = _read(db, conn, link, ws, details=details)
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
            _apply_messages(db, conn, before["messages"], versions, record, receipt_key, epoch, expected_head)
    item, _, _ = _read(db, conn, link, ws, details=details)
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
    *,
    details: bool = False,
) -> dict:
    """Commit one conditional history with its exact retry receipt in the native database."""
    parents._uuid(uid)
    parents._uuid(mutation)
    validate_record(record, details=details)
    if portable_id(record["id"]) != uid:
        raise BookmarkConflict
    intent = fingerprint([epoch, uid, expected_head, record])
    response = None
    try:
        with parents._transaction(db, publication=True) as conn:
            scope = _scope(db, conn, dataset, device, epoch, details=details)
            key = (db.owner_user_id, dataset, device, mutation)
            done = conn.execute(
                """SELECT request_hash,accepted_head FROM research_chat_receipts
                   WHERE owner_id=? AND dataset_id=? AND device_id=? AND mutation_id=?""",
                key,
            ).fetchone()
            if done:
                if done["request_hash"] != intent:
                    raise BookmarkConflict
                item = {"id": uid, "head": done["accepted_head"], "record": record}
            else:
                try:
                    item = _apply(db, conn, key, epoch, uid, expected_head, record, details)
                except (ConflictError, InputError, ValueError) as exc:
                    raise BookmarkConflict from exc
                _observe(conn, db.owner_user_id, dataset, device, item)
                conn.execute(
                    """INSERT INTO research_chat_receipts(owner_id,dataset_id,device_id,mutation_id,request_hash,accepted_head)
                       VALUES(?,?,?,?,?,?)""",
                    (*key, intent, item["head"]),
                )
                if details:
                    files.release(conn, key)
            response = {**scope, **item}
    except KeywordPublicationCommittedCleanupError:
        if response is None:
            raise
        logger.warning("Research chat PUT committed but publication cleanup failed for {}", uid)
    return response


def _file_parent(db, conn, dataset, device, workspace, cid, head):
    """Resolve an observed conditional parent or a collision-free first-link identity."""
    ws = parents._workspace(db, conn, workspace)
    owner = db.owner_user_id
    link = conn.execute(
        "SELECT * FROM research_chat_items WHERE owner_id=? AND conversation_id=?", (owner, cid)
    ).fetchone()
    if head is None:
        if link or conn.execute("SELECT 1 FROM conversations WHERE id=?", (cid,)).fetchone():
            raise BookmarkConflict
        return None
    if (
        not link
        or link["portable_workspace"] != workspace
        or not _seen(conn, owner, dataset, device, portable_id(cid), head)
    ):
        raise BookmarkConflict
    item, _, _ = _read(db, conn, link, ws, details=True)
    if item["head"] != head or item["record"]["deleted"]:
        raise BookmarkConflict
    return item["record"]


def upload(
    db: CharactersRAGDB,
    *,
    dataset_id: str,
    device_id: str,
    owner_epoch: str,
    workspace_id: str,
    conversation_id: str,
    message_id: str,
    position: int,
    descriptor: dict,
    mutation_id: str,
    expected_head: str | None,
    index: int,
    data_base64: str,
    quota: int | None = None,
) -> None:
    """Stage one verified slot for a conditional Research Chat write under device consent."""
    parents._uuid(mutation_id)
    parents._uuid(workspace_id)
    with parents._transaction(db) as conn:
        _scope(db, conn, dataset_id, device_id, owner_epoch, details=True)
        key = (db.owner_user_id, dataset_id, device_id, mutation_id)
        data = files.decode_chunk(workspace_id, conversation_id, message_id, position, descriptor, index, data_base64)
        done = conn.execute(
            """SELECT accepted_head FROM research_chat_receipts
               WHERE owner_id=? AND dataset_id=? AND device_id=? AND mutation_id=?""",
            key,
        ).fetchone()
        if done:
            # A lost acknowledgement can replay all chunks after the native head moved.
            # Require the original workspace and conversation, without re-opening a completed transfer.
            if not conn.execute(
                """SELECT 1 FROM research_chat_items i JOIN research_chat_heads h
                   ON i.owner_id=h.owner_id AND i.portable_id=h.portable_id
                   WHERE h.owner_id=? AND h.dataset_id=? AND h.device_id=? AND h.head=?
                     AND i.portable_workspace=? AND i.conversation_id=?""",
                (db.owner_user_id, dataset_id, device_id, done["accepted_head"], workspace_id, conversation_id),
            ).fetchone():
                raise BookmarkConflict
            return
        _file_parent(db, conn, dataset_id, device_id, workspace_id, conversation_id, expected_head)
        prior = conn.execute("SELECT conversation_id,deleted FROM messages WHERE id=?", (message_id,)).fetchone()
        if prior and (prior["conversation_id"] != conversation_id or prior["deleted"]):
            raise BookmarkConflict
        files.stage(
            conn,
            key,
            owner_epoch,
            workspace_id,
            conversation_id,
            message_id,
            position,
            descriptor,
            expected_head,
            index,
            data,
            quota,
        )


def download(
    db: CharactersRAGDB,
    *,
    dataset_id: str,
    device_id: str,
    owner_epoch: str,
    workspace_id: str,
    conversation_id: str,
    message_id: str,
    position: int,
    head: str,
    index: int,
) -> bytes:
    """Read only a live original at a revision previously observed by this installation."""
    with parents._transaction(db) as conn:
        _scope(db, conn, dataset_id, device_id, owner_epoch, details=True)
        record = _file_parent(db, conn, dataset_id, device_id, workspace_id, conversation_id, head)
        if record:
            for message in record["messages"]:
                if message["id"] == message_id and not message["deleted"]:
                    return files.download(conn, message, position, index)
        raise BookmarkConflict
