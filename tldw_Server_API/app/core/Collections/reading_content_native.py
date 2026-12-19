"""Read and apply portable children through the ordinary Collections tables."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from tldw_Server_API.app.core.Collections.utils import find_highlight_span
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.reading_bookmark_store import BookmarkConflict


class PendingRepresentation(Exception):
    """The child must retain its complete portable definition until the native owner can apply it."""


def _query(db, conn, sql, params, *, lock=False):
    if lock and db.backend_type == BackendType.POSTGRESQL:
        sql += " FOR UPDATE"
    return db.backend.execute(sql, params, connection=conn)


def _parent(db, conn, record, lock=False):
    if record["kind"] == "saved_search":
        return None
    row = _query(
        db,
        conn,
        """SELECT c.id FROM content_items c JOIN reading_bookmark_items b
            ON b.user_id=c.user_id AND b.native_id=c.id
            WHERE c.origin='reading' AND b.user_id=? AND b.portable_id=?""",
        (db.user_id, record["bookmark"]),
        lock=lock,
    ).first
    if not row:
        raise PendingRepresentation
    return row["id"]


def copy_parent(db, conn, record):
    return _parent(db, conn, record, lock=True)


def _note_target(service, dataset, uid):
    """Notes materialization uses the portable object as the native ID only after this dataset applied it."""
    state = service.store.get_object_state(dataset, "notes.note", uid)
    if state is None or state.deleted:
        raise PendingRepresentation
    native_db = getattr(service.materializers.get("notes.note"), "note_db", None)
    if native_db is None or not native_db.note_store.get_note_by_id(uid):
        raise PendingRepresentation
    return uid


def _media_target(db, conn, service, dataset, *, uid=None, local_id=None):
    """Resolve a personal native UUID against a live Media mapping in this dataset."""
    postgres = db.backend_type == BackendType.POSTGRESQL
    if not db.backend.table_exists("media" if postgres else "Media", connection=conn):
        raise PendingRepresentation
    field, wanted = ("CAST(uuid AS TEXT)", uid) if uid is not None else ("id", local_id)
    row = _query(
        db,
        conn,
        f"""SELECT id,uuid FROM Media WHERE {field}=? AND NOT deleted AND NOT is_trash
                 AND COALESCE(visibility,'personal')='personal' AND org_id IS NULL AND team_id IS NULL
                 AND system_operation_id IS NULL AND (CAST(owner_user_id AS TEXT)=? OR
                 (owner_user_id IS NULL AND (? OR client_id=?)))""",  # nosec B608 - field is one fixed identifier.
        (wanted, db.user_id, not postgres, db.user_id),
    ).first
    if row:
        state = service.store.get_object_state(dataset, "media.item", str(row["uuid"]))
        if state is not None and not state.deleted:
            return row
        if db.backend.table_exists("media_original_enrollments", connection=conn):
            marked = _query(
                db,
                conn,
                """SELECT e.personal,e.purged FROM media_original_events e
                    WHERE e.media_uuid=? AND EXISTS(SELECT 1 FROM media_original_enrollments
                    WHERE user_id=? AND dataset=?) ORDER BY e.seq DESC LIMIT 1""",
                (str(row["uuid"]), db.user_id, dataset),
            ).first
            if marked and marked["personal"] and not marked["purged"]:
                return row
    raise PendingRepresentation


def _native_search(query):
    """Translate every clause, requiring an exactly representable native search."""
    from tldw_Server_API.app.core.Utils.reading_saved_search import (
        _normalize_saved_search_query,
        _normalize_saved_search_sort,
    )

    if type(query.get("v")) is not int or query["v"] != 1 or "q" in query:
        raise PendingRepresentation
    values = {k: v for k, v in query.items() if k not in ("v", "text", "sort")}
    # Explicit null means no filter, which the native reader expresses by omitting a field.
    for key in ("status", "favorite", "tags", "domain", "date_from", "date_to"):
        if key in values and values[key] is None:
            del values[key]
    if query.get("text") not in ("", None):
        values["q"] = query["text"]
    if values.get("domain") == "":
        del values["domain"]
    try:
        sort = query.get("sort")
        if sort is not None and _normalize_saved_search_sort(sort) != sort:
            raise PendingRepresentation
        if _normalize_saved_search_query(values) != values:
            raise PendingRepresentation
    except (ValueError, TypeError):
        raise PendingRepresentation from None
    return values, sort


def _search_wire(row):
    raw = json.loads(row["query_json"])
    if not isinstance(raw, dict):
        raise PendingRepresentation
    if {"v", "text"} & raw.keys() or ("sort" in raw and row["sort"] is not None and raw["sort"] != row["sort"]):
        return {"v": 1, "native_query": raw, "sort": row["sort"]}
    query = {"v": 1, **raw}
    if "q" in query:
        query["text"] = query.pop("q")
    if row["sort"] is not None:
        query["sort"] = row["sort"]
    return query


def _anchor(record):
    anchor = record["anchor"]
    if anchor is None:
        return {"strategy": "fuzzy_quote"}
    if set(anchor) - {"strategy", "start", "end", "content_hash_ref", "context_before", "context_after"}:
        raise PendingRepresentation
    if anchor.get("strategy") not in ("exact_offset", "fuzzy_quote"):
        raise PendingRepresentation
    start, end = anchor.get("start"), anchor.get("end")
    if any(x is not None and (type(x) is not int or not 0 <= x < 2**31) for x in (start, end)):
        raise PendingRepresentation
    if start is not None and end is not None and end < start:
        raise PendingRepresentation
    if anchor["strategy"] == "exact_offset" and (start is None or end not in (None, start + len(record["quote"]))):
        raise PendingRepresentation
    if any(
        anchor.get(k) is not None and (not isinstance(anchor[k], str) or "\0" in anchor[k])
        for k in ("content_hash_ref", "context_before", "context_after")
    ):
        raise PendingRepresentation
    return anchor


def supported(record):
    """Return whether this owner can interpret an embedded search or highlight definition."""
    try:
        if record["kind"] == "saved_search":
            _native_search(record["query"])
        elif record["kind"] == "highlight":
            _anchor(record)
    except PendingRepresentation:
        return False
    return True


def read(db, conn, service, dataset, mapping, *, lock=False):
    """Return the current projected native object, preserving every supported anchor and query field."""
    kind, key = mapping["kind"], mapping["native_key"]
    if key is None:
        return None
    record = {"v": 1, "kind": kind}
    if kind == "saved_search":
        row = _query(
            db, conn, "SELECT * FROM saved_searches WHERE user_id=? AND id=?", (db.user_id, int(key)), lock=lock
        ).first
        return (
            {**record, "name": row["name"], "query": _search_wire(row), "created_at": row["created_at"]}
            if row
            else None
        )
    parent = _query(
        db,
        conn,
        """SELECT b.portable_id,c.id,c.created_at,c.media_id FROM content_items c
                    JOIN reading_bookmark_items b ON b.native_id=c.id AND b.user_id=c.user_id
                    WHERE c.user_id=? AND c.id=? AND c.origin='reading'""",
        (db.user_id, mapping["parent_id"]),
        lock=lock,
    ).first
    if not parent:
        return None
    record["bookmark"] = parent["portable_id"]
    if kind == "highlight":
        row = _query(
            db,
            conn,
            "SELECT * FROM reading_highlights WHERE user_id=? AND item_id=? AND id=?",
            (db.user_id, parent["id"], int(key)),
            lock=lock,
        ).first
        if not row:
            return None
        if row["state"] not in ("active", "stale"):
            raise PendingRepresentation
        anchor = {"strategy": row["anchor_strategy"]}
        for wire, native in (
            ("start", "start_offset"),
            ("end", "end_offset"),
            ("content_hash_ref", "content_hash_ref"),
            ("context_before", "context_before"),
            ("context_after", "context_after"),
        ):
            if row[native] is not None:
                anchor[wire] = row[native]
        return {
            **record,
            "quote": row["quote"],
            "color": row["color"],
            "note": row["note"],
            "created_at": row["created_at"],
            "state": "detached" if row["state"] == "stale" else "active",
            "anchor": anchor,
        }
    if kind == "kept_copy":
        from tldw_Server_API.app.core.Collections.reading_copy_custody import native_copy

        descriptor = native_copy(db, conn, parent["id"])
        return {**record, **descriptor} if descriptor is not None else None
    if kind == "note_link":
        note_id = key.partition(":")[2]
        row = _query(
            db,
            conn,
            """SELECT created_at FROM content_item_note_links
                    WHERE user_id=? AND item_id=? AND note_id=?""",
            (db.user_id, parent["id"], note_id),
            lock=lock,
        ).first
        if not row:
            return None
        target = {"domain": "notes.note", "object": _note_target(service, dataset, note_id)}
        return {**record, "target": target, "created_at": row["created_at"]}
    if parent["media_id"] is None:
        return None
    target = _media_target(db, conn, service, dataset, local_id=parent["media_id"])
    metadata = _item_metadata(db, conn, parent["id"])
    if metadata.get("media_uuid") not in (None, str(target["uuid"])):
        # A recycled numeric ID cannot retarget an existing native provenance relationship.
        raise PendingRepresentation
    return {
        **record,
        "target": {"domain": "media.item", "object": str(target["uuid"])},
        "created_at": parent["created_at"],
    }


def _item_metadata(db, conn, parent):
    raw = _query(
        db, conn, "SELECT metadata_json FROM content_items WHERE user_id=? AND id=?", (db.user_id, parent)
    ).scalar
    try:
        value = json.loads(raw) if raw is not None else {}
    except (ValueError, TypeError):
        raise PendingRepresentation from None
    if not isinstance(value, dict):
        raise PendingRepresentation
    return value


def _write_highlight(db, conn, record, parent, previous_key):
    anchor = _anchor(record)
    state = "stale" if record["state"] == "detached" else "active"
    if state == "active":
        metadata = _item_metadata(db, conn, parent)
        text = metadata.get("text")
        if text is not None and not isinstance(text, str):
            raise PendingRepresentation
        if text and not find_highlight_span(
            text,
            record["quote"],
            start_offset=anchor.get("start"),
            end_offset=anchor.get("end"),
            anchor_strategy=anchor["strategy"],
            context_before=anchor.get("context_before"),
            context_after=anchor.get("context_after"),
        ):
            state = "stale"
    values = (
        record["quote"],
        record["color"],
        record["note"],
        record["created_at"],
        anchor["strategy"],
        anchor.get("start"),
        anchor.get("end"),
        anchor.get("content_hash_ref"),
        anchor.get("context_before"),
        anchor.get("context_after"),
        state,
    )
    if previous_key is not None:
        updated = _query(
            db,
            conn,
            """UPDATE reading_highlights SET quote=?,color=?,note=?,created_at=?,anchor_strategy=?,start_offset=?,
               end_offset=?,content_hash_ref=?,context_before=?,context_after=?,state=?
               WHERE user_id=? AND item_id=? AND id=? RETURNING id""",
            (*values, db.user_id, parent, int(previous_key)),
        ).first
    else:
        updated = _query(
            db,
            conn,
            """INSERT INTO reading_highlights(user_id,item_id,quote,color,note,created_at,anchor_strategy,start_offset,
               end_offset,content_hash_ref,context_before,context_after,state)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) RETURNING id""",
            (db.user_id, parent, *values),
        ).first
    if not updated:
        raise BookmarkConflict
    return str(updated["id"])


def install(db, conn, service, dataset, record, previous_key):
    """Install in the native owner or leave the exact value available for later resolution."""
    kind = record["kind"]
    parent = _parent(db, conn, record, lock=True)
    if kind == "highlight":
        return _write_highlight(db, conn, record, parent, previous_key), parent
    if kind == "saved_search":
        query, sort = _native_search(record["query"])
        now = datetime.now(timezone.utc).isoformat()
        existing = _query(
            db, conn, "SELECT id FROM saved_searches WHERE user_id=? AND name=?", (db.user_id, record["name"])
        ).first
        if existing and str(existing["id"]) != previous_key:
            raise BookmarkConflict
        values = (record["name"], json.dumps(query, ensure_ascii=False), sort, record["created_at"], now)
        if previous_key is None:
            result = _query(
                db,
                conn,
                """INSERT INTO saved_searches (user_id,name,query_json,sort,created_at,updated_at)
                            VALUES (?,?,?,?,?,?) ON CONFLICT DO NOTHING RETURNING id""",
                (db.user_id, *values),
            ).first
        else:
            result = _query(
                db,
                conn,
                """UPDATE saved_searches SET name=?,query_json=?,sort=?,created_at=?,updated_at=?
                            WHERE user_id=? AND id=? RETURNING id""",
                (*values, db.user_id, int(previous_key)),
            ).first
        if not result:
            raise BookmarkConflict
        return str(result["id"]), None
    if kind == "kept_copy":
        from tldw_Server_API.app.core.Collections.reading_copy_custody import expect_copy

        expect_copy(db, conn, parent, record)
        return str(parent), parent
    if kind == "media_source":
        result = _media_target(db, conn, service, dataset, uid=record["target"]["object"])
        current = _query(
            db, conn, "SELECT media_id FROM content_items WHERE user_id=? AND id=?", (db.user_id, parent)
        ).first
        if previous_key is None and current["media_id"] is not None:
            raise BookmarkConflict
        metadata = _item_metadata(db, conn, parent)
        metadata["media_uuid"] = str(result["uuid"])
        _query(
            db,
            conn,
            "UPDATE content_items SET media_id=?,metadata_json=? WHERE user_id=? AND id=?",
            (result["id"], json.dumps(metadata, ensure_ascii=False), db.user_id, parent),
        )
        return str(parent), parent
    uid = _note_target(service, dataset, record["target"]["object"])
    key = f"{parent}:{uid}"
    if key == previous_key:
        _query(
            db,
            conn,
            "UPDATE content_item_note_links SET created_at=? WHERE user_id=? AND item_id=? AND note_id=?",
            (record["created_at"], db.user_id, parent, uid),
        )
    else:
        new = _query(
            db,
            conn,
            """INSERT INTO content_item_note_links(user_id,item_id,note_id,created_at)
                     VALUES (?,?,?,?) ON CONFLICT DO NOTHING RETURNING item_id""",
            (db.user_id, parent, uid, record["created_at"]),
        ).first
        if not new:
            raise BookmarkConflict
        if previous_key is not None:
            _query(
                db,
                conn,
                "DELETE FROM content_item_note_links WHERE user_id=? AND item_id=? AND note_id=?",
                (db.user_id, parent, previous_key.partition(":")[2]),
            )
    return key, parent
