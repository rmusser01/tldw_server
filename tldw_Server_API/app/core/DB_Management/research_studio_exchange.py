"""Conditional exchange of completed Studio outputs in their native workspace transaction."""

from __future__ import annotations

import json
from uuid import uuid4

from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import BookmarkConflict, BookmarkSelectionError
from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as parents
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.workspace_store import _WORKSPACE_ARTIFACT_JSON_FIELDS
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError, InputError
from tldw_Server_API.app.core.Sync_Contracts.research_studio import (
    FEATURE,
    MAX_BYTES,
    encoded,
    fingerprint,
    validate_record,
)

_PERSONAL = """a.owner_scope='user' AND (a.owner_id IS NULL OR a.owner_id=i.owner_id)"""
_LINK = "SELECT * FROM research_studio_items WHERE owner_id=? AND portable_id=?"


def _scope(db, conn, dataset, device, epoch, *, enroll=False, require=True):
    scope, _ = parents._scope(db, conn, dataset, device, epoch, lock=True)
    key = (db.owner_user_id, dataset, device)
    if enroll:
        conn.execute(
            """INSERT INTO research_studio_devices(owner_id,dataset_id,device_id)
               VALUES(?,?,?) ON CONFLICT DO NOTHING""",
            key,
        )
    selected = (
        conn.execute(
            "SELECT 1 FROM research_studio_devices WHERE owner_id=? AND dataset_id=? AND device_id=?", key
        ).fetchone()
        is not None
    )
    if require and not selected:
        raise BookmarkSelectionError
    return {**scope, "selected": selected}


def selection(db: CharactersRAGDB, dataset: str, device: str, *, enable_epoch: str | None = None) -> dict:
    """Inspect or enroll Studio separately on a device already syncing owned workspaces."""
    with parents._transaction(db) as conn:
        return _scope(db, conn, dataset, device, enable_epoch, enroll=enable_epoch is not None, require=False)


def _reserve(db, conn):
    """Assign stable page positions without reading artifact bodies or importing native IDs."""
    tenant = " AND w.client_id=i.owner_id" if db.backend_type == BackendType.POSTGRESQL else ""
    conn.execute(
        f"""INSERT INTO research_studio_items(owner_id,portable_id,portable_workspace,native_workspace,native_id)
            SELECT i.owner_id,{parents._portable_uuid_sql(db)},i.portable_id,w.id,a.id
            FROM owned_workspace_items i JOIN workspaces w ON w.id=i.native_id {tenant}
            JOIN workspace_artifacts a ON a.workspace_id=w.id
            WHERE i.owner_id=? AND {parents._ELIGIBLE} AND {_PERSONAL}
              AND NOT EXISTS(SELECT 1 FROM research_studio_items s
                  WHERE s.owner_id=i.owner_id AND s.native_workspace=w.id AND s.native_id=a.id)
            ORDER BY w.id,a.id ON CONFLICT(owner_id,native_workspace,native_id) DO NOTHING""",  # nosec B608
        (db.owner_user_id,),
    )


def _native(db, conn, ws, uid):
    """Lock the current incarnation and exclude malformed or unbounded native sidecars."""
    postgres = db.backend_type == BackendType.POSTGRESQL
    size = "octet_length(a.{})" if postgres else "length(CAST(a.{} AS BLOB))"
    plain = ("title", "content", "content_type", "preview_text", "summary")
    text_size = "+".join("COALESCE(" + size.format(field) + ",0)" for field in plain)
    # Native sidecars use ASCII JSON. Six-byte escapes (or twelve for a surrogate
    # pair) can triple the UTF-8 size. The exact wire limit still applies on capture.
    metadata_size = "+".join("COALESCE(" + size.format(col) + ",0)" for col, _, _ in _WORKSPACE_ARTIFACT_JSON_FIELDS)
    lock = " FOR UPDATE OF a" if postgres else ""
    row = conn.execute(
        f"""SELECT a.* FROM research_studio_items i JOIN workspace_artifacts a
             ON a.workspace_id=i.native_workspace AND a.id=i.native_id
           WHERE i.owner_id=? AND i.portable_id=? AND i.native_workspace=? AND {_PERSONAL}
             AND a.schema_version=1 AND a.status IN ('completed','complete')
             AND a.project_id IS NULL AND a.task_id IS NULL AND a.source_collection_id IS NULL
             AND ({text_size})<=? AND ({metadata_size})<=? {lock}""",  # nosec B608
        (db.owner_user_id, uid, ws, MAX_BYTES, 3 * MAX_BYTES),
    ).fetchone()
    if not row:
        raise BookmarkConflict
    raw = dict(row)
    # The interactive reader tolerates malformed JSON by substituting defaults.
    # Exchange must hold those rows before any lossy fallback or preview logging.
    for column, _, default in _WORKSPACE_ARTIFACT_JSON_FIELDS:
        if raw[column] is not None:
            value = json.loads(raw[column])
            if not isinstance(value, type(default)):
                raise BookmarkConflict
            raw[column] = value
    return db.workspace_store._normalize_workspace_artifact_row(raw)


def _read(db, conn, link, ws):
    from .research_studio_projection import capture

    uid, workspace = link["portable_id"], link["portable_workspace"]
    try:
        if link["native_id"] is None:
            native = None
            record = {"v": 1, "workspace_id": workspace, "deleted": True, "artifact": None}
        else:
            native = _native(db, conn, ws, uid)
            record = capture(db, conn, workspace, native)
        validate_record(record)
        state = fingerprint([uid, link["native_id"], native["version"] if native else None, record])
    except (ValueError, TypeError, RecursionError) as exc:
        raise BookmarkConflict from exc
    # The owner lock serializes observations. Each native revision gets one head
    # across devices, but independent edits on two restored copies cannot converge
    # by coincidence just because their payloads and version counters match.
    head = link["current_head"]
    if state != link["state_hash"]:
        head = fingerprint([state, str(uuid4())])
        conn.execute(
            """UPDATE research_studio_items SET state_hash=?,current_head=?
               WHERE owner_id=? AND portable_id=?""",
            (state, head, db.owner_user_id, uid),
        )
    return {"id": uid, "head": head, "record": record}, native


def _observe(conn, key, item):
    conn.execute(
        """INSERT INTO research_studio_heads(owner_id,dataset_id,device_id,portable_id,head)
           VALUES(?,?,?,?,?) ON CONFLICT DO NOTHING""",
        (*key, item["id"], item["head"]),
    )


def _seen(conn, key, uid, head):
    return (
        conn.execute(
            """SELECT 1 FROM research_studio_heads
           WHERE owner_id=? AND dataset_id=? AND device_id=? AND portable_id=? AND head=?""",
            (*key, uid, head),
        ).fetchone()
        is not None
    )


def _cursor(scope, lower, upper):
    return f"{fingerprint([FEATURE, scope, lower, upper])}.{lower}.{upper}"


def scan(db: CharactersRAGDB, dataset: str, device: str, epoch: str, after: str | None, limit: int) -> dict:
    """Read complete outputs within one high-water mark, holding unresolved items individually."""
    if not 1 <= limit <= 100:
        raise ValueError("Invalid Research Studio page size")
    with parents._transaction(db) as conn:
        scope = _scope(db, conn, dataset, device, epoch)
        owner = db.owner_user_id
        if after is None:
            _reserve(db, conn)
            lower = 0
            upper = conn.execute(
                "SELECT COALESCE(MAX(scan_id),0) AS n FROM research_studio_items WHERE owner_id=?",
                (owner,),
            ).fetchone()["n"]
        else:
            _, low, high = after.split(".")
            lower, upper = int(low), int(high)
            if not 0 < lower <= upper < 2**63 or _cursor(scope, lower, upper) != after:
                raise ValueError("Invalid Research Studio cursor")
        rows = conn.execute(
            """SELECT * FROM research_studio_items WHERE owner_id=? AND scan_id>? AND scan_id<=?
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
                ws = parents._workspace(db, conn, link["portable_workspace"])
                item, _ = _read(db, conn, link, ws)
            except BookmarkConflict:
                held += 1
            else:
                size = len(encoded(item))
                if used and used + size > MAX_BYTES:
                    following = _cursor(scope, last, upper)
                    break
                used += size
                _observe(conn, (owner, dataset, device), item)
                items.append(item)
            last = link["scan_id"]
        return {**scope, "items": items, "held": held, "next": following}


def ancestry(db: CharactersRAGDB, dataset: str, device: str, epoch: str, uid: str, head: str, ancestor: str) -> dict:
    """Check an observed ancestor against the current native incarnation for this device."""
    parents._uuid(uid)
    with parents._transaction(db) as conn:
        scope = _scope(db, conn, dataset, device, epoch)
        link = conn.execute(_LINK, (db.owner_user_id, uid)).fetchone()
        if not link:
            raise BookmarkConflict
        ws = parents._workspace(db, conn, link["portable_workspace"])
        current, _ = _read(db, conn, link, ws)
        if head != current["head"]:
            raise BookmarkConflict
        found = _seen(conn, (db.owner_user_id, dataset, device), uid, ancestor)
        return {**scope, "id": uid, "head": head, "ancestor": ancestor, "descends": found}


def _apply(db, conn, key, uid, expected_head, record):
    from .research_studio_projection import restore

    workspace = record["workspace_id"]
    ws = parents._workspace(db, conn, workspace)
    link = conn.execute(_LINK, (db.owner_user_id, uid)).fetchone()
    if not link:
        if expected_head is not None or record["deleted"]:
            raise BookmarkConflict
        native_id = str(uuid4())
        data = restore(db, conn, record, native_id=native_id)
        db.workspace_store.add_workspace_artifact(ws, data)
        conn.execute(
            """INSERT INTO research_studio_items(owner_id,portable_id,portable_workspace,native_workspace,native_id)
               VALUES(?,?,?,?,?)""",
            (db.owner_user_id, uid, workspace, ws, native_id),
        )
        link = conn.execute(_LINK, (db.owner_user_id, uid)).fetchone()
    else:
        if link["portable_workspace"] != workspace or not _seen(conn, key, uid, expected_head):
            raise BookmarkConflict
        current, native = _read(db, conn, link, ws)
        if current["head"] != expected_head:
            raise BookmarkConflict
        before = current["record"]
        if before == record:
            return current
        if before["deleted"] or (
            not record["deleted"] and before["artifact"]["artifact_type"] != record["artifact"]["artifact_type"]
        ):
            raise BookmarkConflict
        updates = restore(db, conn, record, native_id=native["id"], previous=native)
        db.workspace_store.update_workspace_artifact(ws, native["id"], updates, expected_version=native["version"])
    item, _ = _read(db, conn, link, ws)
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
    """Commit the native Studio version and its exact conditional retry receipt together."""
    parents._uuid(uid)
    parents._uuid(mutation)
    validate_record(record)
    intent = fingerprint([epoch, uid, expected_head, record])
    with parents._transaction(db) as conn:
        scope = _scope(db, conn, dataset, device, epoch)
        key = (db.owner_user_id, dataset, device)
        done = conn.execute(
            """SELECT request_hash,accepted_head FROM research_studio_receipts
               WHERE owner_id=? AND dataset_id=? AND device_id=? AND mutation_id=?""",
            (*key, mutation),
        ).fetchone()
        if done:
            if done["request_hash"] != intent:
                raise BookmarkConflict
            return {**scope, "id": uid, "head": done["accepted_head"], "record": record}
        try:
            item = _apply(db, conn, key, uid, expected_head, record)
        except (ConflictError, InputError, ValueError) as exc:
            raise BookmarkConflict from exc
        _observe(conn, key, item)
        conn.execute(
            """INSERT INTO research_studio_receipts(owner_id,dataset_id,device_id,mutation_id,request_hash,accepted_head)
               VALUES(?,?,?,?,?,?)""",
            (*key, mutation, intent, item["head"]),
        )
        return {**scope, **item}
