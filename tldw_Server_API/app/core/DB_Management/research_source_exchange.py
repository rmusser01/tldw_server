"""Conditional exchange of the owner's ordered native Research source set."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING
from uuid import uuid4

from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import BookmarkConflict, BookmarkSelectionError
from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as parents
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.Storage.storage_interface import StorageError
from tldw_Server_API.app.core.Sync.v2 import media_originals
from tldw_Server_API.app.core.Sync_Contracts.owned_workspaces import encoded, fingerprint
from tldw_Server_API.app.core.Sync_Contracts.research_sources import (
    FEATURE,
    MAX_PAGE_BYTES,
    MAX_SOURCES,
    canonical_id,
    validate_record,
)

if TYPE_CHECKING:
    from .ChaChaNotes_DB import CharactersRAGDB
    from .media_db.native_class import MediaDatabase
    from .media_db.runtime.session import MediaDbSession


def _scope(db, conn, dataset, device, epoch, *, enroll=False) -> dict:
    scope, _ = parents._scope(db, conn, dataset, device, epoch, lock=True)
    args = (db.owner_user_id, dataset, device)
    if enroll:
        conn.execute(
            """INSERT INTO research_source_devices(owner_id,dataset_id,device_id)
               VALUES(?,?,?) ON CONFLICT DO NOTHING""",
            args,
        )
    selected = (
        conn.execute(
            "SELECT 1 FROM research_source_devices WHERE owner_id=? AND dataset_id=? AND device_id=?",
            args,
        ).fetchone()
        is not None
    )
    return {**scope, "selected": selected}


def selection(db: CharactersRAGDB, dataset: str, device: str, *, enable_epoch: str | None = None) -> dict:
    """Enable source exchange separately on a device with an enrolled workspace owner."""
    with parents._transaction(db) as conn:
        return _scope(db, conn, dataset, device, enable_epoch, enroll=enable_epoch is not None)


@contextmanager
def _session(db, media, dataset, device, epoch):
    # Hold the native Media owner's snapshot until the workspace transaction commits.
    # The PostgreSQL advisory lock is also used by ordinary native Media writers.
    with media_originals.owner_session(media, db.owner_user_id) as media_conn, parents._transaction(db) as conn:
        scope = _scope(db, conn, dataset, device, epoch)
        if not scope.pop("selected") or not media_originals.device_selected(
            media_conn, db.owner_user_id, dataset, device
        ):
            raise BookmarkSelectionError
        yield conn, scope, media_conn


def _target(media_conn, owner, *, native_id=None, portable=None):
    """Require the same live, personal original that the enrolled Media owner can serve."""
    if native_id is not None:
        mapped = media_conn.execute("SELECT uuid FROM Media WHERE id=?", (native_id,)).fetchone()
        if mapped is None:
            raise BookmarkConflict
        portable = str(mapped["uuid"])
    try:
        canonical_id(portable)
        entry = media_originals._entry(media_conn, owner, portable)
    except (ValueError, TypeError, OSError, StorageError) as exc:
        raise BookmarkConflict from exc
    if entry is None or entry[0]["record"]["state"] != "active":
        raise BookmarkConflict
    item, _, key = entry
    return key, item["record"]


def _workspace(db, conn, uid):
    tenant = " AND w.client_id=i.owner_id" if db.backend_type == BackendType.POSTGRESQL else ""
    lock = " FOR UPDATE OF w" if db.backend_type == BackendType.POSTGRESQL else ""
    row = conn.execute(
        f"""SELECT w.id,w.source_revision,w.source_selection_explicit
            FROM owned_workspace_items i JOIN workspaces w ON w.id=i.native_id {tenant}
            WHERE i.owner_id=? AND i.portable_id=? AND {parents._ELIGIBLE}{lock}""",  # nosec B608 - fixed predicates
        (db.owner_user_id, uid),
    ).fetchone()
    if row is None:
        raise BookmarkConflict
    return row


def _observe(conn, owner, uid, head):
    conn.execute(
        """INSERT INTO research_source_heads(owner_id,portable_workspace,head)
           VALUES(?,?,?) ON CONFLICT DO NOTHING""",
        (owner, uid, head),
    )


def _read(conn, media, owner, uid, ws, *, include_empty=False):
    """Translate the complete source set before exposing it or adopting any associations."""
    rows = conn.execute(
        """SELECT s.id,s.media_id,s.selected,l.portable_id,l.media_uuid
           FROM workspace_sources s LEFT JOIN research_source_links l
           ON l.owner_id=? AND l.workspace_id=s.workspace_id AND l.native_source=s.id
           WHERE s.workspace_id=? ORDER BY s.position,s.added_at,s.id LIMIT ?""",
        (owner, ws["id"], MAX_SOURCES + 1),
    ).fetchall()
    if len(rows) > MAX_SOURCES:
        raise BookmarkConflict
    explicit = bool(ws["source_selection_explicit"])
    if (
        not include_empty
        and not rows
        and not explicit
        and not conn.execute(
            "SELECT 1 FROM research_source_heads WHERE owner_id=? AND portable_workspace=? LIMIT 1", (owner, uid)
        ).fetchone()
    ):
        return None
    sources, selected, new_links = [], [], []
    for row in rows:
        _, target = _target(media, owner, native_id=row["media_id"])
        target_id = target["media_uuid"]
        pid = row["portable_id"]
        if pid is None:
            pid = str(uuid4())
            new_links.append((owner, pid, ws["id"], row["id"], target_id))
        elif target_id != row["media_uuid"]:
            raise BookmarkConflict
        sources.append({"id": pid, "media_id": target_id})
        if row["selected"]:
            selected.append(pid)
    try:
        record = validate_record({"v": 1, "sources": sources, "selection": selected if explicit else None})
    except ValueError as exc:
        raise BookmarkConflict from exc
    if not explicit and len(selected) != len(rows):
        raise BookmarkConflict
    for link in new_links:
        conn.execute(
            """INSERT INTO research_source_links(owner_id,portable_id,workspace_id,native_source,media_uuid)
               VALUES(?,?,?,?,?)""",
            link,
        )
    head = ws["source_revision"]
    if not head:
        head = str(uuid4())
        conn.execute("UPDATE workspaces SET source_revision=? WHERE id=?", (head, ws["id"]))
    # A restored pre-enrollment copy may independently assign portable source IDs.
    head = fingerprint([head, record])
    _observe(conn, owner, uid, head)
    return {"id": uid, "head": head, "record": record}


def _cursor(scope, lower, upper):
    return f"{fingerprint([FEATURE, scope, lower, upper])}.{lower}.{upper}"


def scan(
    db: CharactersRAGDB,
    media: MediaDatabase | MediaDbSession,
    dataset: str,
    device: str,
    epoch: str,
    after: str | None,
    limit: int,
) -> dict:
    """Read enrolled parents in bounded pages. Report held workspaces without partial sets."""
    if not 1 <= limit <= 100:
        raise ValueError("Invalid Research page size")
    with _session(db, media, dataset, device, epoch) as (conn, scope, targets):
        owner = db.owner_user_id
        if after is None:
            lower = 0
            upper = conn.execute(
                "SELECT COALESCE(MAX(scan_id),0) AS n FROM owned_workspace_items WHERE owner_id=?", (owner,)
            ).fetchone()["n"]
        else:
            _, low, high = after.split(".")
            lower, upper = int(low), int(high)
            if not 0 < lower <= upper < 2**63 or _cursor(scope, lower, upper) != after:
                raise ValueError("Invalid Research scan cursor")
        parents_page = conn.execute(
            f"""SELECT i.scan_id,i.portable_id FROM owned_workspace_items i
                WHERE i.owner_id=? AND i.scan_id>? AND i.scan_id<=?
                AND (EXISTS(SELECT 1 FROM workspaces w WHERE w.id=i.native_id AND {parents._ELIGIBLE})
                     OR EXISTS(SELECT 1 FROM research_source_heads h WHERE h.owner_id=i.owner_id
                               AND h.portable_workspace=i.portable_id))
                ORDER BY i.scan_id LIMIT ?""",  # nosec B608 - fixed native eligibility predicate
            (owner, lower, upper, limit + 1),
        ).fetchall()
        items, held, used, last = [], [], 0, lower
        following = None
        for index, parent in enumerate(parents_page):
            if index == limit:
                following = _cursor(scope, last, upper)
                break
            uid = parent["portable_id"]
            try:
                ws = _workspace(db, conn, uid)
                item = _read(conn, targets, owner, uid, ws)
            except BookmarkConflict:
                held.append(uid)
            else:
                if item:
                    size = len(encoded(item))
                    if used and used + size > MAX_PAGE_BYTES:
                        following = _cursor(scope, last, upper)
                        break
                    items.append(item)
                    used += size
            last = parent["scan_id"]
        return {**scope, "items": items, "next": following, "held": len(held), "held_ids": held}


def ancestry(
    db: CharactersRAGDB,
    media: MediaDatabase | MediaDbSession,
    dataset: str,
    device: str,
    epoch: str,
    uid: str,
    head: str,
    ancestor: str,
) -> dict:
    """Prove that a previously observed head belongs to this native workspace history."""
    canonical_id(uid)
    with _session(db, media, dataset, device, epoch) as (conn, scope, targets):
        ws = _workspace(db, conn, uid)
        item = _read(conn, targets, db.owner_user_id, uid, ws)
        if not item or item["head"] != head:
            raise BookmarkConflict
        found = (
            conn.execute(
                "SELECT 1 FROM research_source_heads WHERE owner_id=? AND portable_workspace=? AND head=?",
                (db.owner_user_id, uid, ancestor),
            ).fetchone()
            is not None
        )
        return {**scope, "id": uid, "head": head, "ancestor": ancestor, "descends": found}


def _apply(db, conn, targets, ws_id, before, record):
    """Preserve surviving native source IDs, annotations, and review state."""
    owner = db.owner_user_id
    desired = []
    selected = None if record["selection"] is None else set(record["selection"])
    for row in record["sources"]:
        pid, portable = row["id"], row["media_id"]
        key, target = _target(targets, owner, portable=portable)
        link = conn.execute(
            "SELECT workspace_id,native_source,media_uuid FROM research_source_links WHERE owner_id=? AND portable_id=?",
            (owner, pid),
        ).fetchone()
        if link and (link["workspace_id"] != ws_id or link["media_uuid"] != portable):
            raise BookmarkConflict
        desired.append((row, key, target, link))
    wanted = {row["id"] for row in record["sources"]}
    for row in before["sources"]:
        if row["id"] not in wanted:
            conn.execute(
                """DELETE FROM workspace_sources WHERE workspace_id=? AND id=(
                   SELECT native_source FROM research_source_links WHERE owner_id=? AND portable_id=?)""",
                (ws_id, owner, row["id"]),
            )
    for pos, (row, key, target, link) in enumerate(desired):
        pid = row["id"]
        active = selected is None or pid in selected
        native = link["native_source"] if link else None
        if native is None:
            native = str(uuid4())
            if conn.execute(
                "SELECT 1 FROM workspace_sources WHERE workspace_id=? AND id=?", (ws_id, native)
            ).fetchone():
                raise BookmarkConflict
            db.workspace_store.add_workspace_source(
                ws_id,
                {
                    "id": native,
                    "media_id": key,
                    "title": target["title"],
                    "source_type": target["media_type"],
                    "position": pos,
                    "selected": active,
                },
            )
            if link:
                conn.execute(
                    "UPDATE research_source_links SET native_source=? WHERE owner_id=? AND portable_id=?",
                    (native, owner, pid),
                )
            else:
                conn.execute(
                    """INSERT INTO research_source_links(owner_id,portable_id,workspace_id,native_source,media_uuid)
                       VALUES(?,?,?,?,?)""",
                    (owner, pid, ws_id, native, row["media_id"]),
                )
        else:
            conn.execute(
                """UPDATE workspace_sources SET position=?,selected=?,version=version+1
                   WHERE workspace_id=? AND id=? AND (position<>? OR selected<>?)""",
                (pos, active, ws_id, native, pos, active),
            )
    db.workspace_store.set_source_selection_mode(conn, ws_id, explicit=selected is not None)


def put(
    db: CharactersRAGDB,
    media: MediaDatabase | MediaDbSession,
    dataset: str,
    device: str,
    epoch: str,
    uid: str,
    mutation: str,
    expected_head: str | None,
    record: dict,
) -> dict:
    """Apply a complete conditional association edit and its replay receipt in one transaction."""
    canonical_id(uid)
    canonical_id(mutation)
    validate_record(record)
    intent = fingerprint([epoch, uid, expected_head, record])
    with _session(db, media, dataset, device, epoch) as (conn, scope, targets):
        owner = db.owner_user_id
        key = (owner, dataset, device, mutation)
        done = conn.execute(
            """SELECT request_hash,accepted_head FROM research_source_receipts
               WHERE owner_id=? AND dataset_id=? AND device_id=? AND mutation_id=?""",
            key,
        ).fetchone()
        if done:
            if done["request_hash"] != intent:
                raise BookmarkConflict
            return {**scope, "id": uid, "head": done["accepted_head"], "record": record}
        ws = _workspace(db, conn, uid)
        current = _read(conn, targets, owner, uid, ws)
        if expected_head != (current["head"] if current else None):
            raise BookmarkConflict
        before = current["record"] if current else {"v": 1, "sources": [], "selection": None}
        if before != record:
            _apply(db, conn, targets, ws["id"], before, record)
        saved = _read(conn, targets, owner, uid, _workspace(db, conn, uid), include_empty=True)
        if not saved or saved["record"] != record:
            raise BookmarkConflict
        conn.execute(
            """INSERT INTO research_source_receipts(owner_id,dataset_id,device_id,mutation_id,request_hash,accepted_head)
               VALUES(?,?,?,?,?,?)""",
            (*key, intent, saved["head"]),
        )
        return {**scope, **saved}
