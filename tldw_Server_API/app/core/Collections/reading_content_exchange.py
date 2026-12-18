"""Device-selected Reading List content in the authenticated native Collections owner."""

from __future__ import annotations

import json
from contextlib import contextmanager
from uuid import uuid4

from tldw_Server_API.app.core.Collections import reading_bookmark_exchange as bookmarks
from tldw_Server_API.app.core.DB_Management import reading_content_native as native
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, UniqueConstraintError
from tldw_Server_API.app.core.feature_flags import (
    is_collections_reading_archive_controls_enabled,
    is_collections_reading_note_links_enabled,
    is_collections_reading_saved_searches_enabled,
)
from tldw_Server_API.app.core.Sync_Contracts.reading_bookmarks import fingerprint
from tldw_Server_API.app.core.Sync_Contracts.reading_content import FEATURE, portable_id, validate_record


def _sql(db, conn, text, args=()):
    return db.backend.execute(text, args, connection=conn)


def enabled() -> bool:
    """The bundled selection requires all three operator-controlled native features."""
    return (
        is_collections_reading_archive_controls_enabled()
        and is_collections_reading_note_links_enabled()
        and is_collections_reading_saved_searches_enabled()
    )


@contextmanager
def _native_write(db, conn):
    """Release unfinished native changes before retaining the portable request for another scan."""
    _sql(db, conn, "SAVEPOINT apply_reading_child")
    try:
        yield
    except (native.PendingRepresentation, bookmarks.BookmarkConflict):
        _sql(db, conn, "ROLLBACK TO SAVEPOINT apply_reading_child")
        _sql(db, conn, "RELEASE SAVEPOINT apply_reading_child")
        raise
    _sql(db, conn, "RELEASE SAVEPOINT apply_reading_child")


def _scope(db, conn, dataset, device, *, selected=True, epoch=None):
    if not enabled():
        raise bookmarks.BookmarkSelectionError
    scope = bookmarks._scope(db, conn, dataset, device, require_selected=selected)
    if epoch is not None and scope["owner_epoch"] != epoch:
        raise bookmarks.BookmarkEpochError
    scope["selected"] = scope["selected"] and bool(
        _sql(
            db,
            conn,
            "SELECT 1 FROM reading_content_devices WHERE user_id=? AND dataset_id=? AND device_id=?",
            (db.user_id, dataset, device),
        ).first
    )
    if selected and not scope["selected"]:
        raise bookmarks.BookmarkSelectionError
    return scope


def selection(db, dataset, device, *, enable_epoch=None):
    """Choose content independently for a device already enrolled in bookmarks."""
    if enable_epoch is None:
        with db._operation_backend_pin(), db._read_snapshot() as conn:
            return _scope(db, conn, dataset, device, selected=False)
    with db.transaction() as conn:
        bookmarks.writer_barrier(db, conn, exclusive=True)
        bookmarks._scope(db, conn, dataset, device)
        _scope(db, conn, dataset, device, epoch=enable_epoch, selected=False)
        _sql(
            db,
            conn,
            "INSERT INTO reading_content_devices VALUES (?,?,?) ON CONFLICT DO NOTHING",
            (db.user_id, dataset, device),
        )
        return _scope(db, conn, dataset, device)


def _discover(db, conn, dataset):
    """Allocate identities from native keys without loading note text, saved queries or file contents."""
    uid = (
        "gen_random_uuid()::text"
        if db.backend_type == BackendType.POSTGRESQL
        else "lower(hex(randomblob(4))||'-'||hex(randomblob(2))||'-4'||substr(hex(randomblob(2)),2)"
        "||'-a'||substr(hex(randomblob(2)),2)||'-'||hex(randomblob(6)))"
    )
    parent = " JOIN reading_bookmark_items b ON b.user_id=n.user_id AND b.native_id="
    for kind, key, parent_id, source in (
        ("highlight", "CAST(n.id AS TEXT)", "n.item_id", "reading_highlights n" + parent + "n.item_id"),
        ("saved_search", "CAST(n.id AS TEXT)", "NULL", "saved_searches n"),
        (
            "note_link",
            "CAST(n.item_id AS TEXT)||':'||n.note_id",
            "n.item_id",
            "content_item_note_links n" + parent + "n.item_id",
        ),
        ("media_source", "CAST(n.id AS TEXT)", "n.id", "content_items n" + parent + "n.id AND n.media_id IS NOT NULL"),
    ):
        _sql(
            db,
            conn,
            f"""INSERT INTO reading_content_items(user_id,dataset_id,portable_id,kind,native_key,parent_id)
             SELECT n.user_id,?,{uid},?,{key},{parent_id} FROM {source} WHERE n.user_id=? AND NOT EXISTS
               (SELECT 1 FROM reading_content_items m WHERE m.user_id=n.user_id AND m.dataset_id=? AND
                m.kind=? AND m.native_key={key})
             ORDER BY {key} ON CONFLICT DO NOTHING""",  # nosec B608 - fixed expressions above.
            (dataset, kind, db.user_id, dataset, kind),
        )
    from .reading_copy_custody import native_copies

    for native_key, item_id, _descriptor in native_copies(db, conn, unmapped_dataset=dataset):
        _sql(
            db,
            conn,
            """INSERT INTO reading_content_items(user_id,dataset_id,portable_id,kind,native_key,parent_id)
             SELECT ?,?,?,'kept_copy',?,? WHERE EXISTS
             (SELECT 1 FROM reading_bookmark_items WHERE user_id=? AND native_id=?) ON CONFLICT DO NOTHING""",
            (db.user_id, dataset, str(uuid4()), native_key, item_id, db.user_id, item_id),
        )


def _item(db, conn, dataset, uid):
    return _sql(
        db,
        conn,
        "SELECT * FROM reading_content_items WHERE user_id=? AND dataset_id=? AND portable_id=?",
        (db.user_id, dataset, uid),
    ).first


def _attach(db, conn, service, dataset, mapping, record):
    if record["kind"] == "kept_copy" and mapping["native_key"] is None:
        from .reading_copy_custody import native_copy

        parent = native.copy_parent(db, conn, record)
        if native_copy(db, conn, parent) is not None:
            raise bookmarks.BookmarkConflict
    try:
        key, parent_id = native.install(db, conn, service, dataset, record, mapping["native_key"])
    except UniqueConstraintError:
        raise bookmarks.BookmarkConflict from None
    existing = _sql(
        db,
        conn,
        """SELECT portable_id FROM reading_content_items
                WHERE user_id=? AND dataset_id=? AND kind=? AND native_key=?""",
        (db.user_id, dataset, mapping["kind"], key),
    ).first
    if existing and existing["portable_id"] != mapping["portable_id"]:
        raise bookmarks.BookmarkConflict
    result = native.read(db, conn, service, dataset, {**mapping, "native_key": key, "parent_id": parent_id})
    if result is None:
        raise bookmarks.BookmarkConflict
    _sql(
        db,
        conn,
        """UPDATE reading_content_items SET native_key=?,parent_id=?,native_hash=?,record_json=?,pending=0
         WHERE user_id=? AND dataset_id=? AND portable_id=?""",
        (
            key,
            parent_id,
            fingerprint(result),
            json.dumps(record, ensure_ascii=False),
            db.user_id,
            dataset,
            mapping["portable_id"],
        ),
    )


def _snapshot(db, conn, service, scope, mapping, *, resolve=False, lock=False):
    """Return a wire entry and whether its portable definition awaits a native dependency."""
    dataset, uid = scope["dataset_id"], mapping["portable_id"]
    saved = json.loads(mapping["record_json"]) if mapping["record_json"] else None
    held = False
    if mapping["pending"]:
        held = True
        record = saved
        if resolve:
            try:
                if mapping["native_key"] is not None:
                    previous = native.read(db, conn, service, dataset, mapping, lock=True)
                    if fingerprint(previous) != mapping["native_hash"]:
                        raise native.PendingRepresentation
                # The dependency may have appeared after a device disconnected.
                # Keep the old native value intact on an independent collision.
                with _native_write(db, conn):
                    _attach(db, conn, service, dataset, mapping, record)
            except (native.PendingRepresentation, bookmarks.BookmarkConflict):
                pass
            else:
                held = False
    else:
        try:
            actual = native.read(db, conn, service, dataset, mapping, lock=lock)
            if actual is not None:
                validate_record(actual)
            if actual is not None and saved is not None and mapping["native_hash"] == fingerprint(actual):
                record = saved
            else:
                record = actual
            if record is not None:
                held = not native.supported(record)
                if resolve and mapping["native_hash"] != fingerprint(actual):
                    _sql(
                        db,
                        conn,
                        """UPDATE reading_content_items SET native_hash=?,record_json=?
                         WHERE user_id=? AND dataset_id=? AND portable_id=?""",
                        (fingerprint(actual), json.dumps(record, ensure_ascii=False), db.user_id, dataset, uid),
                    )
        except (ValueError, native.PendingRepresentation):
            if saved is None:
                return None, True
            record, held = saved, True
    fresh = _item(db, conn, dataset, uid)
    return {
        "id": uid,
        "record": record,
        "head": fingerprint([scope["owner_epoch"], uid, fresh["revision"], record]),
    }, held


def _window(db, conn, scope, after):
    if after is None:
        upper = _sql(
            db,
            conn,
            """SELECT COALESCE(MAX(scan_id),0) FROM reading_content_items
                                    WHERE user_id=? AND dataset_id=?""",
            (db.user_id, scope["dataset_id"]),
        ).scalar
        return 0, int(upper)
    try:
        signature, lo, hi = after.split(".")
        if signature == fingerprint([FEATURE, scope, lo, hi]) and 0 < int(lo) <= int(hi) < 2**63:
            return int(lo), int(hi)
    except (AttributeError, ValueError):
        pass
    raise ValueError("Invalid Reading List content cursor")


def scan(db, dataset, device, epoch, after, limit, *, service):
    """Page by stable scan identity and retry retained dependencies inside the owner transaction."""
    with db.transaction() as conn:
        bookmarks.writer_barrier(db, conn, exclusive=True)
        scope = _scope(db, conn, dataset, device, epoch=epoch)
        del scope["selected"]
        if after is None:
            _discover(db, conn, dataset)
        lo, hi = _window(db, conn, scope, after)
        page = _sql(
            db,
            conn,
            """SELECT * FROM reading_content_items WHERE user_id=? AND dataset_id=?
                    AND scan_id>? AND scan_id<=? ORDER BY scan_id LIMIT ?""",
            (db.user_id, dataset, lo, hi, limit + 1),
        ).rows
        items, held = [], 0
        for mapping in page[:limit]:
            entry, pending = _snapshot(db, conn, service, scope, mapping, resolve=True, lock=True)
            held += int(pending)
            if entry:
                items.append(entry)
        following = None
        if len(page) > limit:
            lower, upper = str(page[limit - 1]["scan_id"]), str(hi)
            following = ".".join((fingerprint([FEATURE, scope, lower, upper]), lower, upper))
        return {**scope, "items": items, "held": held, "next": following}


def put(db, dataset, device, epoch, uid, mutation, expected, record, *, service):
    """Apply an expected-head write with an atomic, historical replay receipt."""
    portable_id(uid)
    validate_record(record)
    with db.transaction() as conn:
        bookmarks.writer_barrier(db, conn, exclusive=True)
        scope = _scope(db, conn, dataset, device, epoch=epoch)
        del scope["selected"]
        proof = fingerprint([epoch, uid, expected, record])
        key = (db.user_id, dataset, device, mutation)
        receipt = _sql(
            db,
            conn,
            """SELECT request_hash,accepted_head FROM reading_content_receipts
                      WHERE user_id=? AND dataset_id=? AND device_id=? AND mutation_id=?""",
            key,
        ).first
        if receipt:
            if receipt["request_hash"] != proof:
                raise bookmarks.BookmarkConflict
            return {**scope, "id": uid, "head": receipt["accepted_head"], "record": record}

        mapping = _item(db, conn, dataset, uid)
        if mapping:
            current, _held = _snapshot(db, conn, service, scope, mapping, lock=True)
            if (
                not current
                or current["record"] is None
                or current["head"] != expected
                or current["record"]["kind"] != record["kind"]
                or current["record"].get("bookmark") != record.get("bookmark")
            ):
                raise bookmarks.BookmarkConflict
            mapping = _item(db, conn, dataset, uid)
        elif expected is not None:
            raise bookmarks.BookmarkConflict
        else:
            _sql(
                db,
                conn,
                """INSERT INTO reading_content_items(user_id,dataset_id,portable_id,kind,pending)
                 VALUES (?,?,?,?,1)""",
                (db.user_id, dataset, uid, record["kind"]),
            )
            mapping = _item(db, conn, dataset, uid)
        try:
            with _native_write(db, conn):
                _attach(db, conn, service, dataset, mapping, record)
        except native.PendingRepresentation:
            _sql(
                db,
                conn,
                """UPDATE reading_content_items SET record_json=?, pending=1
                 WHERE user_id=? AND dataset_id=? AND portable_id=?""",
                (json.dumps(record, ensure_ascii=False), db.user_id, dataset, uid),
            )
        revision = _sql(
            db,
            conn,
            """UPDATE reading_content_items SET revision=revision+1
                        WHERE user_id=? AND dataset_id=? AND portable_id=? RETURNING revision""",
            (db.user_id, dataset, uid),
        ).scalar
        head = fingerprint([epoch, uid, revision, record])
        _sql(db, conn, "INSERT INTO reading_content_receipts VALUES (?,?,?,?,?,?)", (*key, proof, head))
        return {**scope, "id": uid, "head": head, "record": record}


def copy_descriptor(db, conn, dataset, device, epoch, uid, head):
    """Require the current selected kept-copy descriptor and native parent in the caller's transaction."""
    portable_id(uid)
    bookmarks.writer_barrier(db, conn, exclusive=True)
    scope = _scope(db, conn, dataset, device, epoch=epoch)
    mapping = _item(db, conn, dataset, uid)
    if not mapping or mapping["kind"] != "kept_copy" or mapping["pending"]:
        raise bookmarks.BookmarkConflict
    current, held = _snapshot(db, conn, None, scope, mapping, lock=True)
    if held or not current or current["record"] is None or current["head"] != head:
        raise bookmarks.BookmarkConflict
    return current["record"], mapping["parent_id"]


def retire_parent(db, conn, parent):
    """Retire child identities when a native Reading bookmark leaves or is removed."""
    _sql(
        db,
        conn,
        """UPDATE reading_content_items SET native_key=NULL,record_json=NULL,native_hash=NULL,
         pending=0,revision=revision+1 WHERE user_id=? AND parent_id=?""",
        (db.user_id, parent),
    )


def capture_kept_edit(db, conn, previous, current):
    """Advance the kept-copy head on native reselection, including a return to the same bytes."""
    if previous is None or current.origin != "reading" or previous.metadata_json == current.metadata_json:
        return
    from .reading_copy_custody import _metadata, explicit_archive_id

    old_id = explicit_archive_id(_metadata(previous.metadata_json))
    new_id = explicit_archive_id(_metadata(current.metadata_json))
    if old_id != new_id:
        _sql(
            db,
            conn,
            """UPDATE reading_content_items SET revision=revision+1
             WHERE user_id=? AND kind='kept_copy' AND native_key=?""",
            (db.user_id, str(current.id)),
        )
