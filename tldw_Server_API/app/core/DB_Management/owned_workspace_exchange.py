"""Conditional named workspace exchange in the authenticated native ChaChaNotes database."""

from __future__ import annotations

from contextlib import contextmanager
from uuid import UUID, uuid4

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.reading_bookmark_store import (
    BookmarkConflict,
    BookmarkEpochError,
    BookmarkSelectionError,
)
from tldw_Server_API.app.core.Utils.sync_wire.owned_workspaces import (
    FEATURE,
    MAX_BYTES,
    encoded,
    fingerprint,
    validate_record,
)

_ELIGIBLE = """w.id!='workspace-default' AND w.deleted=FALSE AND w.system_operation_state IS NULL
               AND w.native_chat_admission_closed=FALSE"""
# Read the row and its revision in the same statement snapshot on PostgreSQL.
_MAPPED = """SELECT i.scan_id,i.portable_id,i.native_id,i.initial_head,{bounded_name} AS name,{bounded_description} AS description,w.archived,w.version,
        COALESCE((SELECT e.head FROM owned_workspace_changes e WHERE e.owner_id=i.owner_id
                  AND e.portable_id=i.portable_id ORDER BY e.revision DESC LIMIT 1),i.initial_head) AS head
    FROM owned_workspace_items i JOIN workspaces w ON w.id=i.native_id {owner_join}"""


def _mapped_query(db) -> str:
    # A legacy native value can exceed the wire limit. Bound both SQL results before
    # fetching a page and keep a NULL name as the marker for an unrepresentable row.
    size = "octet_length({field})" if db.backend_type == BackendType.POSTGRESQL else "length(CAST({field} AS BLOB))"
    fits = f"{size.format(field='w.name')} <= {MAX_BYTES} AND COALESCE({size.format(field='w.description')},0) <= {MAX_BYTES}"
    return _MAPPED.format(
        bounded_name=f"CASE WHEN {fits} THEN w.name END",
        bounded_description=f"CASE WHEN {fits} THEN w.description END",
        owner_join="AND w.client_id=i.owner_id" if db.backend_type == BackendType.POSTGRESQL else "",
    )


def _uuid(value: str) -> None:
    if not isinstance(value, str) or str(UUID(value)) != value:
        raise ValueError("Expected a canonical UUID")


@contextmanager
def _transaction(db: CharactersRAGDB, *, publication: bool = False):
    """Pin the native transaction and verify its account before exposing workspace content."""
    if db.backend_type == BackendType.POSTGRESQL and db.client_id != db.owner_user_id:
        raise BookmarkSelectionError
    with (db._keyword_publication() if publication else db.transaction()) as conn:
        if db.backend_type == BackendType.POSTGRESQL:
            actor = conn.execute("SELECT current_setting('app.current_user_id',true) AS id").fetchone()["id"]
            if actor != db.owner_user_id:
                raise BookmarkSelectionError
        yield conn


def _scope(db, conn, dataset, device, epoch=None, *, require_selected=True, lock=False):
    owner = db.owner_user_id
    if not require_selected:
        if db.backend_type == BackendType.SQLITE:
            # Each physical SQLite library belongs to a single authenticated user,
            # even when older native rows were written by device-labelled clients.
            prior = conn.execute("SELECT owner_id FROM owned_workspace_stores LIMIT 1").fetchone()
            if prior is not None and prior["owner_id"] != owner:
                raise BookmarkSelectionError
        conn.execute(
            """INSERT INTO owned_workspace_stores(owner_id,generation) VALUES(?,?)
               ON CONFLICT(owner_id) DO NOTHING""",
            (owner, str(uuid4())),
        )
    query = "SELECT generation FROM owned_workspace_stores WHERE owner_id=?"
    if lock and db.backend_type == BackendType.POSTGRESQL:
        query += " FOR UPDATE"
    meta = conn.execute(query, (owner,)).fetchone()
    if meta is None:
        raise BookmarkSelectionError
    if epoch is not None and meta["generation"] != epoch:
        raise BookmarkEpochError
    selected = (
        conn.execute(
            "SELECT 1 FROM owned_workspace_devices WHERE owner_id=? AND dataset_id=? AND device_id=?",
            (owner, dataset, device),
        ).fetchone()
        is not None
    )
    if require_selected and not selected:
        raise BookmarkSelectionError
    return {"owner_epoch": meta["generation"], "dataset_id": dataset, "device_id": device}, selected


def selection(db: CharactersRAGDB, dataset: str, device: str, *, enable_epoch: str | None = None) -> dict:
    """Observe the home generation or enroll the specified authentic device."""
    with _transaction(db) as conn:
        scope, selected = _scope(db, conn, dataset, device, enable_epoch, require_selected=False, lock=True)
        if enable_epoch is not None:
            conn.execute(
                """INSERT INTO owned_workspace_devices(owner_id,dataset_id,device_id)
                   VALUES(?,?,?) ON CONFLICT(owner_id,dataset_id,device_id) DO NOTHING""",
                (db.owner_user_id, dataset, device),
            )
            selected = True
        return {**scope, "selected": selected}


def _workspace(db, conn, workspace):
    """Lock an eligible workspace in the authenticated library for a child operation."""
    postgres = db.backend_type == BackendType.POSTGRESQL
    tenant = " AND w.client_id=i.owner_id" if postgres else ""
    lock = " FOR UPDATE OF w" if postgres else ""
    row = conn.execute(
        f"""SELECT w.id FROM owned_workspace_items i JOIN workspaces w ON w.id=i.native_id {tenant}
            WHERE i.owner_id=? AND i.portable_id=? AND {_ELIGIBLE}{lock}""",  # nosec B608
        (db.owner_user_id, workspace),
    ).fetchone()
    if not row:
        raise BookmarkConflict
    return row["id"]


def _portable_uuid_sql(db) -> str:
    """Generate a fresh portable identity per row in a native backfill."""
    return (
        "gen_random_uuid()::text"
        if db.backend_type == BackendType.POSTGRESQL
        else "lower(hex(randomblob(4))||'-'||hex(randomblob(2))||'-4'||substr(hex(randomblob(2)),2)"
        "||'-a'||substr(hex(randomblob(2)),2)||'-'||hex(randomblob(6)))"
    )


def _map_new(db, conn):
    # Reserve local IDs without reading names or descriptions. An insertion during
    # the bounded pass receives a fresh scan key on the following scan.
    uid = _portable_uuid_sql(db)
    owner_filter = "AND w.client_id=?" if db.backend_type == BackendType.POSTGRESQL else ""
    params = (
        (db.owner_user_id, db.owner_user_id, db.owner_user_id) if owner_filter else (db.owner_user_id, db.owner_user_id)
    )
    conn.execute(
        f"""INSERT INTO owned_workspace_items(owner_id,portable_id,native_id)
            SELECT ?,{uid},w.id FROM workspaces w
            WHERE {_ELIGIBLE} {owner_filter} AND NOT EXISTS (
              SELECT 1 FROM owned_workspace_items i WHERE i.owner_id=? AND i.native_id=w.id)
            ORDER BY w.id ON CONFLICT(owner_id,native_id) DO NOTHING""",  # nosec B608 - fixed backend expressions
        params,
    )


def _native_record(row):
    return validate_record(
        {
            "v": 1,
            "name": row["name"],
            "description": "" if row["description"] is None else row["description"],
            "archived": bool(row["archived"]),
        }
    )


def _cursor(scope, lower: int, upper: int) -> str:
    return f"{fingerprint([FEATURE, scope, lower, upper])}.{lower}.{upper}"


def scan(db: CharactersRAGDB, dataset: str, device: str, epoch: str, after: str | None, limit: int) -> dict:
    """Read eligible owned workspace identities within one high-water mark."""
    if not 1 <= limit <= 100:
        raise ValueError("Invalid workspace page size")
    with _transaction(db) as conn:
        scope, _ = _scope(db, conn, dataset, device, epoch, lock=after is None)
        if after is None:
            _map_new(db, conn)
            lower = 0
            upper = conn.execute(
                "SELECT COALESCE(MAX(scan_id),0) AS upper_id FROM owned_workspace_items WHERE owner_id=?",
                (db.owner_user_id,),
            ).fetchone()["upper_id"]
        else:
            _, low, high = after.split(".")
            lower, upper = int(low), int(high)
            if not (0 < lower <= upper < 2**63) or _cursor(scope, lower, upper) != after:
                raise ValueError("Invalid workspace scan cursor")
        rows = conn.execute(
            _mapped_query(db)
            + f" WHERE i.owner_id=? AND i.scan_id>? AND i.scan_id<=? AND {_ELIGIBLE} ORDER BY i.scan_id LIMIT ?",
            (db.owner_user_id, lower, upper, limit + 1),
        ).fetchall()
        items, held, used, last = [], 0, 0, lower
        following = None
        for index, row in enumerate(rows):
            if index == limit:
                following = _cursor(scope, last, upper)
                break
            try:
                record = _native_record(row)
            except ValueError:
                held += 1
            else:
                size = len(encoded(record))
                if used and used + size > MAX_BYTES:
                    following = _cursor(scope, last, upper)
                    break
                used += size
                items.append({"id": row["portable_id"], "head": row["head"], "record": record})
            last = row["scan_id"]
        return {**scope, "items": items, "next": following, "held": held}


def _mapped(db, conn, uid):
    return conn.execute(
        _mapped_query(db) + f" WHERE i.owner_id=? AND i.portable_id=? AND {_ELIGIBLE}", (db.owner_user_id, uid)
    ).fetchone()


def ancestry(db: CharactersRAGDB, dataset: str, device: str, epoch: str, uid: str, head: str, ancestor: str) -> dict:
    """Prove the ancestor belongs to the native workspace currently at this head."""
    _uuid(uid)
    with _transaction(db) as conn:
        scope, _ = _scope(db, conn, dataset, device, epoch)
        link = conn.execute(
            "SELECT native_id FROM owned_workspace_items WHERE owner_id=? AND portable_id=?",
            (db.owner_user_id, uid),
        ).fetchone()
        if (
            link is None
            or not link["native_id"]
            or not db.workspace_store.get_workspace(link["native_id"], conn=conn, for_update=True)
        ):
            raise BookmarkConflict
        row = _mapped(db, conn, uid)
        if row is None or row["head"] != head:
            raise BookmarkConflict
        found = (
            ancestor == row["initial_head"]
            or conn.execute(
                "SELECT 1 FROM owned_workspace_changes WHERE owner_id=? AND portable_id=? AND head=?",
                (db.owner_user_id, uid, ancestor),
            ).fetchone()
            is not None
        )
        return {**scope, "id": uid, "head": head, "ancestor": ancestor, "descends": found}


def _check_new_active_name(db, conn, name, *, except_id=None):
    """Check newly claimed names using the same Unicode comparison as Chatbook."""
    query = f"SELECT w.id,w.name FROM workspaces w WHERE {_ELIGIBLE} AND w.archived=FALSE"  # nosec B608 - fixed predicate
    params = []
    if db.backend_type == BackendType.POSTGRESQL:
        query += " AND w.client_id=?"
        params.append(db.owner_user_id)
    if except_id is not None:
        query += " AND w.id!=?"
        params.append(except_id)
    target = name.casefold()
    after = None
    while True:
        page_query = query if after is None else query + " AND w.id>?"
        page_args = params if after is None else [*params, after]
        page = conn.execute(page_query + " ORDER BY w.id LIMIT 100", tuple(page_args)).fetchall()
        if any(isinstance(row["name"], str) and row["name"].strip().casefold() == target for row in page):
            raise BookmarkConflict
        if len(page) < 100:
            return
        after = page[-1]["id"]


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
    """Commit the native edit, immutable lineage, and retry receipt together."""
    _uuid(uid)
    _uuid(mutation)
    validate_record(record)
    intent = fingerprint([epoch, uid, expected_head, record])
    with _transaction(db) as conn:
        scope, _ = _scope(db, conn, dataset, device, epoch, lock=True)
        key = (db.owner_user_id, dataset, device, mutation)
        done = conn.execute(
            """SELECT request_hash,accepted_head FROM owned_workspace_receipts
               WHERE owner_id=? AND dataset_id=? AND device_id=? AND mutation_id=?""",
            key,
        ).fetchone()
        if done is not None:
            if done["request_hash"] != intent:
                raise BookmarkConflict
            return {**scope, "id": uid, "head": done["accepted_head"], "record": record}
        link = conn.execute(
            "SELECT native_id FROM owned_workspace_items WHERE owner_id=? AND portable_id=?", (db.owner_user_id, uid)
        ).fetchone()
        if link is None:
            if expected_head is not None:
                raise BookmarkConflict
            if not record["archived"]:
                _check_new_active_name(db, conn, record["name"])
            native_id = str(uuid4())
            db.workspace_store.upsert_workspace(
                native_id,
                record["name"],
                description=record["description"],
                archived=record["archived"],
                initial_assistant_opt_out=True,
                create_only=True,
            )
            conn.execute(
                "INSERT INTO owned_workspace_items(owner_id,portable_id,native_id) VALUES(?,?,?)",
                (db.owner_user_id, uid, native_id),
            )
        else:
            if not link["native_id"]:
                raise BookmarkConflict
            # Native PATCH/DELETE and this comparison serialize on the same product row.
            locked = db.workspace_store.get_workspace(link["native_id"], conn=conn, for_update=True)
            current = _mapped(db, conn, uid)
            if not locked or current is None or current["head"] != expected_head:
                raise BookmarkConflict
            try:
                before = _native_record(current)
            except ValueError as exc:
                raise BookmarkConflict from exc
            if not record["archived"] and (
                before["archived"] or before["name"].casefold() != record["name"].casefold()
            ):
                _check_new_active_name(db, conn, record["name"], except_id=link["native_id"])
            if before != record:
                db.workspace_store.update_workspace(
                    link["native_id"],
                    {
                        field: record[field]
                        for field in ("name", "description", "archived")
                        if before[field] != record[field]
                    },
                    current["version"],
                )
        saved = _mapped(db, conn, uid)
        if saved is None or _native_record(saved) != record:
            raise BookmarkConflict
        conn.execute(
            """INSERT INTO owned_workspace_receipts(owner_id,dataset_id,device_id,mutation_id,request_hash,accepted_head)
               VALUES(?,?,?,?,?,?)""",
            (*key, intent, saved["head"]),
        )
        return {**scope, "id": uid, "head": saved["head"], "record": record}
