"""Native personal collections and their device exchange in the authenticated Collections database."""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4, uuid5

from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import (
    BookmarkConflict,
    BookmarkEpochError,
    BookmarkSelectionError,
    check_collections_actor,
)
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.Sync_Contracts.personal_collections import (
    FEATURE,
    MAX_BYTES,
    fingerprint,
    validate_record,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase


def schema(postgres: bool) -> str:
    """Install ordered, revisioned objects and device receipts in the same native store."""
    key = "BIGSERIAL" if postgres else "INTEGER"
    return f"""
    CREATE TABLE IF NOT EXISTS personal_collections (
        scan_id {key} PRIMARY KEY, user_id TEXT NOT NULL, id TEXT NOT NULL,
        revision BIGINT NOT NULL CHECK (revision > 0), record_json TEXT NOT NULL,
        record_bytes INTEGER NOT NULL, UNIQUE (user_id,id)
    );
    CREATE INDEX IF NOT EXISTS idx_personal_collection_scan ON personal_collections(user_id,scan_id);
    CREATE TABLE IF NOT EXISTS personal_collection_versions (
        user_id TEXT NOT NULL, id TEXT NOT NULL, owner_epoch TEXT NOT NULL,
        revision BIGINT NOT NULL CHECK (revision > 0), head TEXT NOT NULL,
        PRIMARY KEY (user_id,id,owner_epoch,revision),
        FOREIGN KEY (user_id,id) REFERENCES personal_collections(user_id,id)
    );
    CREATE TABLE IF NOT EXISTS personal_collection_creations (
        user_id TEXT NOT NULL, id TEXT NOT NULL, request_hash TEXT NOT NULL,
        PRIMARY KEY (user_id,id), FOREIGN KEY (user_id,id) REFERENCES personal_collections(user_id,id)
    );
    CREATE TABLE IF NOT EXISTS personal_collection_devices (
        user_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
        PRIMARY KEY (user_id,dataset_id,device_id)
    );
    CREATE TABLE IF NOT EXISTS personal_collection_receipts (
        user_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL, mutation_id TEXT NOT NULL,
        request_hash TEXT NOT NULL, accepted_head TEXT NOT NULL,
        PRIMARY KEY (user_id,dataset_id,device_id,mutation_id)
    );
    """


@contextmanager
def _read(db):
    with db._operation_backend_pin(), db._read_snapshot() as conn:
        check_collections_actor(db, conn)
        yield conn


@contextmanager
def _write(db):
    with db.transaction() as conn:
        check_collections_actor(db, conn)
        if db.backend_type == BackendType.POSTGRESQL:
            # Reserve even a previously absent collection or mutation key until commit.
            # SQLite's native write transaction already starts with BEGIN IMMEDIATE.
            db.backend.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(?,0))",
                ("personal-collections/" + db.user_id,),
                connection=conn,
            )
        yield conn


def _envelope(row) -> dict:
    return {"id": row["id"], "revision": row["revision"], "record": json.loads(row["record_json"])}


def _check_id(collection_id: str) -> None:
    if str(UUID(collection_id)) != collection_id:
        raise ValueError("Invalid personal collection identity")


def _lookup(db, conn, collection_id: str) -> dict | None:
    _check_id(collection_id)
    row = db.backend.execute(
        "SELECT id,revision,record_json FROM personal_collections WHERE user_id=? AND id=?",
        (db.user_id, collection_id),
        connection=conn,
    ).first
    return _envelope(row) if row is not None else None


def _owner_epoch(db, generation: str) -> str:
    return str(uuid5(UUID(generation), db.user_id))


def _head(epoch: str, native: dict) -> str:
    digest = fingerprint([epoch, native["id"], native["revision"], native["record"]])
    return f"{native['revision']}.{digest}"


def _version_head(db, conn, epoch: str, collection_id: str, revision: int) -> str | None:
    head: str | None = db.backend.execute(
        "SELECT head FROM personal_collection_versions WHERE user_id=? AND id=? AND owner_epoch=? AND revision=?",
        (db.user_id, collection_id, epoch, revision),
        connection=conn,
    ).scalar
    return head


def _remember(db, conn, epoch: str, native: dict) -> str:
    head = _head(epoch, native)
    db.backend.execute(
        "INSERT INTO personal_collection_versions(user_id,id,owner_epoch,revision,head) VALUES (?,?,?,?,?)",
        (db.user_id, native["id"], epoch, native["revision"], head),
        connection=conn,
    )
    return head


def _save(db, conn, collection_id, record, previous, epoch=None) -> tuple[dict, str]:
    if epoch is None:
        generation = db.backend.execute(
            "SELECT generation FROM reading_bookmark_store WHERE singleton=1", connection=conn
        ).scalar
        epoch = _owner_epoch(db, generation)
    body = json.dumps(record, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    size = len(body.encode("utf-8"))
    if previous is None:
        db.backend.execute(
            "INSERT INTO personal_collections(user_id,id,revision,record_json,record_bytes) VALUES (?,?,1,?,?)",
            (db.user_id, collection_id, body, size),
            connection=conn,
        )
        revision = 1
    else:
        previous_revision = previous["revision"]
        # A catalog upgraded in place can prove its last visible version before replacing it.
        if _version_head(db, conn, epoch, collection_id, previous_revision) is None:
            _remember(db, conn, epoch, previous)
        revision = previous_revision + 1
        result = db.backend.execute(
            "UPDATE personal_collections SET revision=?,record_json=?,record_bytes=? WHERE user_id=? AND id=? AND revision=?",
            (revision, body, size, db.user_id, collection_id, previous_revision),
            connection=conn,
        )
        if result.rowcount != 1:
            raise BookmarkConflict
    native = {"id": collection_id, "revision": revision, "record": record}
    return native, _remember(db, conn, epoch, native)


def create(db: CollectionsDatabase, record: dict, creation_id: str | None = None) -> dict:
    """Create once per optional draft UUID, preserving the first response across later edits."""
    validate_record(record)
    if creation_id is not None:
        _check_id(creation_id)
    request_hash = fingerprint(record) if creation_id is not None else None
    with _write(db) as conn:
        if creation_id is None:
            result, _ = _save(db, conn, str(uuid4()), record, None)
            return result
        existing = db.backend.execute(
            """SELECT r.request_hash FROM personal_collections c LEFT JOIN personal_collection_creations r
               ON r.user_id=c.user_id AND r.id=c.id WHERE c.user_id=? AND c.id=?""",
            (db.user_id, creation_id),
            connection=conn,
        ).first
        if existing is not None:
            # An occupied ID without this receipt belongs to a different creation path.
            if existing["request_hash"] != request_hash:
                raise BookmarkConflict
            return {"id": creation_id, "revision": 1, "record": record}
        result, _ = _save(db, conn, creation_id, record, None)
        db.backend.execute(
            "INSERT INTO personal_collection_creations(user_id,id,request_hash) VALUES (?,?,?)",
            (db.user_id, creation_id, request_hash),
            connection=conn,
        )
        return result


def get(db: CollectionsDatabase, collection_id: str) -> dict:
    """Open the collection or report an unknown identity in the caller's account."""
    with _read(db) as conn:
        result = _lookup(db, conn, collection_id)
        if result is None:
            raise KeyError(collection_id)
        return result


def replace(db: CollectionsDatabase, collection_id: str, expected_revision: int, record: dict) -> dict:
    """Replace the collection atomically at the observed native revision."""
    validate_record(record)
    with _write(db) as conn:
        previous = _lookup(db, conn, collection_id)
        if previous is None:
            raise KeyError(collection_id)
        if previous["revision"] != expected_revision:
            raise BookmarkConflict
        result, _ = _save(db, conn, collection_id, record, previous)
        return result


def _bounded_page(db, conn, candidates, limit: int) -> tuple[list[dict], int | None]:
    """Fetch at least the first available body, then as many as fit in the page budget."""
    if not candidates:
        return [], None
    first = candidates[0]["scan_id"]
    last = first
    used = candidates[0]["record_bytes"]
    for candidate in candidates[1:limit]:
        if used + candidate["record_bytes"] > MAX_BYTES:
            break
        last = candidate["scan_id"]
        used += candidate["record_bytes"]
    rows = db.backend.execute(
        """SELECT id,revision,record_json FROM personal_collections
           WHERE user_id=? AND scan_id BETWEEN ? AND ? ORDER BY scan_id""",
        (db.user_id, first, last),
        connection=conn,
    ).rows
    continuation = last if last < candidates[-1]["scan_id"] else None
    return [_envelope(row) for row in rows], continuation


def list_collections(db: CollectionsDatabase, limit: int, offset: int) -> dict:
    """List active and archived collections in creation order in one read snapshot."""
    with _read(db) as conn:
        total = db.backend.execute(
            "SELECT COUNT(*) FROM personal_collections WHERE user_id=?",
            (db.user_id,),
            connection=conn,
        ).scalar
        candidates = db.backend.execute(
            "SELECT scan_id,record_bytes FROM personal_collections WHERE user_id=? ORDER BY scan_id LIMIT ? OFFSET ?",
            (db.user_id, limit, offset),
            connection=conn,
        ).rows
        items, _ = _bounded_page(db, conn, candidates, limit)
        return {"items": items, "total": total}


def _scope(db, conn, dataset: str, device: str, *, epoch=None, require_selected=True) -> dict:
    # The historical bookmark store owns the generation of this Collections database.
    row = db.backend.execute(
        """SELECT generation, EXISTS(SELECT 1 FROM personal_collection_devices
           WHERE user_id=? AND dataset_id=? AND device_id=?) AS selected
           FROM reading_bookmark_store WHERE singleton=1""",
        (db.user_id, dataset, device),
        connection=conn,
    ).first
    if row is None:
        raise BookmarkSelectionError
    current = _owner_epoch(db, row["generation"])
    if epoch is not None and epoch != current:
        raise BookmarkEpochError
    selected = bool(row["selected"])
    if require_selected and not selected:
        raise BookmarkSelectionError
    return {"dataset_id": dataset, "device_id": device, "owner_epoch": current, "selected": selected}


def selection(db: CollectionsDatabase, dataset: str, device: str, *, enable_epoch: str | None = None) -> dict:
    """Observe or explicitly enroll this device for personal collections on the observed owner."""
    if enable_epoch is None:
        with _read(db) as conn:
            return _scope(db, conn, dataset, device, require_selected=False)
    with _write(db) as conn:
        scope = _scope(db, conn, dataset, device, epoch=enable_epoch, require_selected=False)
        db.backend.execute(
            "INSERT INTO personal_collection_devices(user_id,dataset_id,device_id) VALUES (?,?,?) ON CONFLICT DO NOTHING",
            (db.user_id, dataset, device),
            connection=conn,
        )
        return {**scope, "selected": True}


def _item(epoch: str, native: dict) -> dict:
    return {"id": native["id"], "head": _head(epoch, native), "record": native["record"]}


def _cursor(scope: dict, lower: int, upper: int) -> str:
    return f"{fingerprint([FEATURE, scope, lower, upper])}.{lower}.{upper}"


def scan(db: CollectionsDatabase, dataset: str, device: str, epoch: str, after: str | None, limit: int) -> dict:
    """Page current heads through a high-water mark pinned to this device and generation."""
    with _read(db) as conn:
        scope = _scope(db, conn, dataset, device, epoch=epoch)
        del scope["selected"]
        if after is None:
            lower = 0
            upper = db.backend.execute(
                "SELECT COALESCE(MAX(scan_id),0) FROM personal_collections WHERE user_id=?",
                (db.user_id,),
                connection=conn,
            ).scalar
        else:
            _, low, high = after.split(".")
            lower, upper = int(low), int(high)
            if not (0 < lower <= upper < 2**63) or _cursor(scope, lower, upper) != after:
                raise ValueError("Invalid personal collection cursor")
        candidates = db.backend.execute(
            """SELECT scan_id,record_bytes FROM personal_collections
               WHERE user_id=? AND scan_id>? AND scan_id<=? ORDER BY scan_id LIMIT ?""",
            (db.user_id, lower, upper, limit + 1),
            connection=conn,
        ).rows
        items, last = _bounded_page(db, conn, candidates, limit)
        following = _cursor(scope, last, upper) if last is not None else None
        return {**scope, "items": [_item(epoch, native) for native in items], "next": following, "held": 0}


def ancestry(
    db: CollectionsDatabase, dataset: str, device: str, epoch: str, collection_id: str, head: str, ancestor: str
) -> dict:
    """Check a remembered ancestor against the exact current head in one scoped read snapshot."""
    with _read(db) as conn:
        scope = _scope(db, conn, dataset, device, epoch=epoch)
        del scope["selected"]
        _check_id(collection_id)
        current = db.backend.execute(
            """SELECT c.revision,v.head FROM personal_collections c LEFT JOIN personal_collection_versions v
               ON v.user_id=c.user_id AND v.id=c.id AND v.owner_epoch=? AND v.revision=c.revision
               WHERE c.user_id=? AND c.id=?""",
            (epoch, db.user_id, collection_id),
            connection=conn,
        ).first
        if current is None:
            raise BookmarkConflict
        # Only catalogs upgraded without evidence need to read the record body.
        current_head = current["head"]
        if not current_head:
            native = _lookup(db, conn, collection_id)
            if native is None:
                raise BookmarkConflict
            current_head = _head(epoch, native)
        if current_head != head:
            raise BookmarkConflict
        descends = ancestor == head
        if not descends:
            revision = re.match(r"([1-9][0-9]{0,18})\.", ancestor)
            if revision and (number := int(revision[1])) < current["revision"]:
                descends = _version_head(db, conn, epoch, collection_id, number) == ancestor
        return {**scope, "id": collection_id, "head": head, "ancestor": ancestor, "descends": descends}


def put(
    db: CollectionsDatabase,
    dataset: str,
    device: str,
    epoch: str,
    collection_id: str,
    mutation_id: str,
    expected_head: str | None,
    record: dict[str, Any],
) -> dict:
    """Commit a conditional native write and its immutable retry receipt on the same connection."""
    validate_record(record)
    request_hash = fingerprint([epoch, collection_id, expected_head, record])
    with _write(db) as conn:
        scope = _scope(db, conn, dataset, device, epoch=epoch)
        del scope["selected"]
        key = (db.user_id, dataset, device, mutation_id)
        receipt = db.backend.execute(
            """SELECT request_hash,accepted_head FROM personal_collection_receipts
               WHERE user_id=? AND dataset_id=? AND device_id=? AND mutation_id=?""",
            key,
            connection=conn,
        ).first
        if receipt is not None:
            if receipt["request_hash"] != request_hash:
                raise BookmarkConflict
            return {**scope, "id": collection_id, "head": receipt["accepted_head"], "record": record}
        native = _lookup(db, conn, collection_id)
        head = _head(epoch, native) if native is not None else None
        if head != expected_head:
            raise BookmarkConflict
        _, saved_head = _save(db, conn, collection_id, record, native, epoch)
        db.backend.execute(
            """INSERT INTO personal_collection_receipts(user_id,dataset_id,device_id,mutation_id,request_hash,accepted_head)
               VALUES (?,?,?,?,?,?)""",
            (*key, request_hash, saved_head),
            connection=conn,
        )
        return {**scope, "id": collection_id, "head": saved_head, "record": record}
