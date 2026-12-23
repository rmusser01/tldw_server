"""Selected, personal Reading List exchange backed by the native Collections transaction."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import UUID, uuid5

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.reading_bookmark_store import (
    BookmarkConflict as BookmarkConflict,
)
from tldw_Server_API.app.core.DB_Management.reading_bookmark_store import (
    BookmarkEpochError as BookmarkEpochError,
)
from tldw_Server_API.app.core.DB_Management.reading_bookmark_store import (
    BookmarkSelectionError as BookmarkSelectionError,
)
from tldw_Server_API.app.core.DB_Management.reading_bookmark_store import (
    _record as _record,
)
from tldw_Server_API.app.core.DB_Management.reading_bookmark_store import (
    capture_native as capture_native,
)
from tldw_Server_API.app.core.DB_Management.reading_bookmark_store import (
    check_collections_actor as check_collections_actor,
)
from tldw_Server_API.app.core.DB_Management.reading_bookmark_store import (
    ledger_schema as ledger_schema,
)
from tldw_Server_API.app.core.DB_Management.reading_bookmark_store import (
    retire_native as retire_native,
)
from tldw_Server_API.app.core.DB_Management.reading_bookmark_store import (
    writer_barrier as writer_barrier,
)
from tldw_Server_API.app.core.Sync_Contracts.reading_bookmarks import fingerprint, validate_record


def available(settings, dataset=None) -> bool:
    return bool(
        settings.server_trusted_encryption.ready
        and "server_trusted_v1" in settings.encryption_policies
        and (
            dataset is None
            or (
                dataset.scope_type == "personal"
                and dataset.workspace_id is None
                and dataset.encryption_policy == "server_trusted_v1"
                and dataset.metadata.get("default_personal") is True
                and dataset.metadata.get("client_family") == "chatbook"
            )
        )
    )


def check_binding(service, db, user: str, dataset_id: str, device_id: str) -> None:
    check_owner_binding(service, db.user_id, user, dataset_id, device_id)


def check_owner_binding(service, owner_id: str, user: str, dataset_id: str, device_id: str) -> None:
    """Require the product owner, registered Chatbook installation and reserved personal home."""
    from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError

    try:
        device = service._require_registered_device(user, device_id)
        dataset = service._require_dataset_access(user_id=user, dataset_id=dataset_id)
    except SyncStoreError as exc:
        raise BookmarkSelectionError from exc
    default = service._profile_manager()._default_personal_dataset(user)
    if (
        owner_id != user
        or device.client_type != "chatbook"
        or dataset.owner_user_id != user
        or default is None
        or default.dataset_id != dataset_id
        or not available(service.settings, dataset)
    ):
        raise BookmarkSelectionError


def _scope(db, conn, dataset: str, device: str, *, require_selected=True) -> dict:
    check_collections_actor(db, conn)
    row = db.backend.execute(
        """SELECT generation, EXISTS (SELECT 1 FROM reading_bookmark_devices
           WHERE user_id=? AND dataset_id=? AND device_id=?) AS selected
           FROM reading_bookmark_store WHERE singleton=1""",
        (db.user_id, dataset, device),
        connection=conn,
    ).first
    if row is None or (require_selected and not row["selected"]):
        raise BookmarkSelectionError
    epoch = str(uuid5(UUID(row["generation"]), db.user_id))
    return {"dataset_id": dataset, "device_id": device, "owner_epoch": epoch, "selected": bool(row["selected"])}


def selection(db, dataset: str, device: str, *, enable_epoch: str | None = None) -> dict:
    if enable_epoch is None:
        with db._operation_backend_pin(), db._read_snapshot() as conn:
            return _scope(db, conn, dataset, device, require_selected=False)
    with db.transaction() as conn:
        check_collections_actor(db, conn)
        writer_barrier(db, conn, exclusive=True)
        if _scope(db, conn, dataset, device, require_selected=False)["owner_epoch"] != enable_epoch:
            raise BookmarkEpochError
        first = not db.backend.execute(
            "SELECT 1 FROM reading_bookmark_devices WHERE user_id=? LIMIT 1",
            (db.user_id,),
            connection=conn,
        ).first
        db.backend.execute(
            "INSERT INTO reading_bookmark_devices VALUES (?,?,?) ON CONFLICT DO NOTHING",
            (db.user_id, dataset, device),
            connection=conn,
        )
        if first:
            # Allocate identities in one indexed pass. The native bodies are read in bounded scan pages.
            uid = (
                "gen_random_uuid()::text"
                if db.backend_type == BackendType.POSTGRESQL
                else (
                    "lower(hex(randomblob(4))||'-'||hex(randomblob(2))||'-4'||substr(hex(randomblob(2)),2)"
                    "||'-a'||substr(hex(randomblob(2)),2)||'-'||hex(randomblob(6)))"
                )
            )
            db.backend.execute(
                f"""INSERT INTO reading_bookmark_items(user_id,portable_id,native_id)
                    SELECT user_id,{uid},id FROM content_items WHERE user_id=? AND origin='reading' ORDER BY id
                    ON CONFLICT(user_id,native_id) DO NOTHING""",  # nosec B608 - fixed backend UUID expression.
                (db.user_id,),
                connection=conn,
            )
        return _scope(db, conn, dataset, device)


def _change(epoch, mapping, row) -> dict:
    record = _record(row) if row is not None and row.origin == "reading" else None
    if record is not None:
        validate_record(record)
    uid = mapping["portable_id"]
    head = fingerprint([epoch, uid, mapping["revision"], record])
    return {"id": uid, "head": head, "record": record}


def _page_window(db, conn, scope, after):
    if after is None:
        last = db.backend.execute(
            "SELECT COALESCE(MAX(scan_id),0) FROM reading_bookmark_items WHERE user_id=?",
            (db.user_id,),
            connection=conn,
        ).scalar
        return 0, int(last)
    try:
        signature, lower, upper = after.split(".")
        if signature != fingerprint([scope, lower, upper]) or not (0 < int(lower) <= int(upper) < 2**63):
            raise ValueError
        return int(lower), int(upper)
    except (AttributeError, ValueError):
        raise ValueError("Invalid Reading List scan cursor") from None


def scan(db, dataset: str, device: str, after: str | None, limit: int) -> dict:
    with db._operation_backend_pin(), db._read_snapshot() as conn:
        scope = _scope(db, conn, dataset, device)
        scope.pop("selected")
        lower, upper = _page_window(db, conn, scope, after)
        page = db.backend.execute(
            """SELECT scan_id,portable_id,native_id,revision FROM reading_bookmark_items
               WHERE user_id=? AND scan_id>? AND scan_id<=? ORDER BY scan_id LIMIT ?""",
            (db.user_id, lower, upper, limit + 1),
            connection=conn,
        ).rows
        held = (
            0
            if after is not None
            else int(
                db.backend.execute(
                    "SELECT COUNT(*) FROM saved_searches WHERE user_id=?",
                    (db.user_id,),
                    connection=conn,
                ).scalar
            )
        )
        items = []
        native_ids = [m["native_id"] for m in page[:limit] if m["native_id"] is not None]
        rows = {}
        if native_ids:
            placeholders = ",".join("?" for _ in native_ids)
            tags = db._fetch_tags_for_item_ids(native_ids, connection=conn)
            # Cached article bodies and archive metadata can be much larger than the bookmark.
            for row in db.backend.execute(
                f"""SELECT id,user_id,origin,url,canonical_url,title,summary,notes,status,favorite,
                    published_at,read_at,created_at FROM content_items
                    WHERE user_id=? AND origin='reading' AND id IN ({placeholders})""",  # nosec B608
                (db.user_id, *native_ids),
                connection=conn,
            ).rows:
                rows[row["id"]] = db._row_to_content_item(row, tags.get(row["id"], []))
            for table in ("reading_highlights", "content_item_note_links"):
                held += int(
                    db.backend.execute(
                        f"SELECT COUNT(*) FROM {table} WHERE user_id=? AND item_id IN ({placeholders})",  # nosec B608
                        (db.user_id, *native_ids),
                        connection=conn,
                    ).scalar
                )
        for mapping in page[:limit]:
            try:
                entry = _change(scope["owner_epoch"], mapping, rows.get(mapping["native_id"]))
            except ValueError:
                held += 1
            else:
                items.append(entry)
        following = None
        if len(page) > limit:
            lower_text, upper_text = str(page[limit - 1]["scan_id"]), str(upper)
            following = ".".join((fingerprint([scope, lower_text, upper_text]), lower_text, upper_text))
        return {**scope, "items": items, "next": following, "held": held}


def _mapping(db, conn, uid):
    return db.backend.execute(
        "SELECT portable_id,native_id,revision FROM reading_bookmark_items WHERE user_id=? AND portable_id=?",
        (db.user_id, uid),
        connection=conn,
    ).first


def _write_native(db, conn, uid, record, previous):
    item_id = previous.id if previous is not None else None
    urls = (record["url"], record["canonical_url"])
    collision = db.backend.execute(
        """SELECT id FROM content_items WHERE user_id=? AND id<>?
           AND (url IN (?,?) OR canonical_url IN (?,?)) LIMIT 1""",
        (db.user_id, item_id if item_id is not None else -1, *urls, *urls),
        connection=conn,
    ).first
    if collision:
        raise BookmarkConflict
    values = (
        *urls,
        db._domain_from_url(record["canonical_url"]),
        record["title"],
        record["summary"],
        record["note"],
        record["status"],
        int(record["favorite"]),
        record["published_at"],
        record["read_at"],
        record["created_at"],
        datetime.now(timezone.utc).isoformat(),
    )
    if item_id is None:
        row = db.backend.execute(
            """INSERT INTO content_items(user_id,origin,origin_type,url,canonical_url,domain,title,summary,notes,
               status,favorite,published_at,read_at,created_at,updated_at)
               VALUES (?,'reading','sync',?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING RETURNING id""",
            (db.user_id, *values),
            connection=conn,
        ).first
        if row is None:
            raise BookmarkConflict
        item_id = row["id"]
        db.backend.execute(
            "INSERT INTO reading_bookmark_items(user_id,portable_id,native_id) VALUES (?,?,?)",
            (db.user_id, uid, item_id),
            connection=conn,
        )
    else:
        db.backend.execute(
            """UPDATE content_items SET url=?,canonical_url=?,domain=?,title=?,summary=?,notes=?,status=?,favorite=?,
               published_at=?,read_at=?,created_at=?,updated_at=? WHERE user_id=? AND id=? AND origin='reading'""",
            (*values, db.user_id, item_id),
            connection=conn,
        )
    actual = db._finish_content_item_edit(conn, item_id, previous, record["tags"], "replace_tags")
    if _record(actual) != record:
        # A vocabulary's first-seen spelling may differ; roll the entire edit back.
        raise BookmarkConflict
    return actual


def put(db, dataset: str, device: str, epoch: str, uid: str, mutation: str, expected: str | None, record: dict) -> dict:
    validate_record(record)
    if str(UUID(uid)) != uid:
        raise ValueError("Invalid bookmark identity")
    with db.transaction() as conn:
        check_collections_actor(db, conn)
        writer_barrier(db, conn, exclusive=True)
        scope = _scope(db, conn, dataset, device)
        scope.pop("selected")
        if scope["owner_epoch"] != epoch:
            raise BookmarkEpochError
        key = (db.user_id, dataset, device, mutation)
        request_hash = fingerprint([epoch, uid, expected, record])
        receipt = db.backend.execute(
            """SELECT request_hash,accepted_head FROM reading_bookmark_receipts
               WHERE user_id=? AND dataset_id=? AND device_id=? AND mutation_id=?""",
            key,
            connection=conn,
        ).first
        if receipt:
            if receipt["request_hash"] != request_hash:
                raise BookmarkConflict
            return {**scope, "id": uid, "head": receipt["accepted_head"], "record": record}
        mapping = _mapping(db, conn, uid)
        previous = None
        if mapping is None:
            if expected is not None:
                raise BookmarkConflict
        else:
            try:
                if mapping["native_id"] is not None:
                    previous = db.get_content_item(mapping["native_id"], connection=conn)
                before = _change(epoch, mapping, previous)
            except (KeyError, ValueError):
                raise BookmarkConflict from None
            if before["record"] is None or before["head"] != expected:
                raise BookmarkConflict
        actual = _write_native(db, conn, uid, record, previous)
        result = _change(epoch, _mapping(db, conn, uid), actual)
        db.backend.execute(
            "INSERT INTO reading_bookmark_receipts VALUES (?,?,?,?,?,?)",
            (*key, request_hash, result["head"]),
            connection=conn,
        )
        return {**scope, **result}
