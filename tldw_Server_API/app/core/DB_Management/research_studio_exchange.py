"""Conditional exchange of completed Studio outputs in their native workspace transaction."""

from __future__ import annotations

import json
from uuid import UUID, uuid4

from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as parents
from tldw_Server_API.app.core.DB_Management import research_studio_files as transfer
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.workspace_store import _WORKSPACE_ARTIFACT_JSON_FIELDS
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError, InputError
from tldw_Server_API.app.core.DB_Management.reading_bookmark_store import BookmarkConflict, BookmarkSelectionError
from tldw_Server_API.app.core.Utils.sync_wire.research_studio import (
    FEATURE,
    MAX_BYTES,
    encoded,
    file_manifest,
    fingerprint,
    originals,
    supports_history,
    validate_record,
)
from tldw_Server_API.app.core.Utils.sync_wire.research_studio_deck import revise_deck
from tldw_Server_API.app.core.Utils.sync_wire.research_studio_files import (
    FEATURE as FILE_FEATURE,
)
from tldw_Server_API.app.core.Utils.sync_wire.research_studio_files import (
    FILE_TYPES,
    describe_file,
    describe_project,
)

_PERSONAL = """a.owner_scope='user' AND (a.owner_id IS NULL OR a.owner_id=i.owner_id)"""
_LINKS = """SELECT i.*,f.portable_id IS NOT NULL AS is_file FROM research_studio_items i
            LEFT JOIN research_studio_file_items f ON f.owner_id=i.owner_id AND f.portable_id=i.portable_id
            WHERE i.owner_id=?"""
_LINK = _LINKS + " AND i.portable_id=?"


def _scope(db, conn, dataset, device, epoch, *, enroll=False, require=True, files=False) -> dict:
    scope, _ = parents._scope(db, conn, dataset, device, epoch, lock=True)
    key = (db.owner_user_id, dataset, device)
    if enroll and not files:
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
    if files:
        if not selected:
            raise BookmarkSelectionError
        if enroll:
            conn.execute(
                """INSERT INTO research_studio_file_devices(owner_id,dataset_id,device_id)
                   VALUES(?,?,?) ON CONFLICT DO NOTHING""",
                key,
            )
        selected = (
            conn.execute(
                "SELECT 1 FROM research_studio_file_devices WHERE owner_id=? AND dataset_id=? AND device_id=?", key
            ).fetchone()
            is not None
        )
    if require and not selected:
        raise BookmarkSelectionError
    return {**scope, "selected": selected}


def selection(
    db: CharactersRAGDB, dataset: str, device: str, *, enable_epoch: str | None = None, files: bool = False
) -> dict:
    """Inspect or enroll Studio separately on a device already syncing owned workspaces."""
    with parents._transaction(db) as conn:
        return _scope(
            db, conn, dataset, device, enable_epoch, enroll=enable_epoch is not None, require=False, files=files
        )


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

    # The foreign key on the base mapping clears native_id on deletion. Keep the
    # revision class independently so an older device never sees a file tombstone.
    conn.execute(
        """INSERT INTO research_studio_file_items(owner_id,portable_id)
           SELECT i.owner_id,i.portable_id FROM research_studio_items i JOIN workspace_artifacts a
             ON a.workspace_id=i.native_workspace AND a.id=i.native_id
           WHERE i.owner_id=? AND a.artifact_type IN (?,?,?,?) ON CONFLICT DO NOTHING""",
        (db.owner_user_id, *FILE_TYPES),
    )


def _native(db, conn, ws, native_id, *, portable_id=None):
    """Lock the current incarnation and exclude malformed or unbounded native sidecars."""
    postgres = db.backend_type == BackendType.POSTGRESQL
    size = "octet_length(a.{})" if postgres else "length(CAST(a.{} AS BLOB))"
    plain = ("title", "content", "content_type", "preview_text", "summary")
    text_size = "+".join("COALESCE(" + size.format(field) + ",0)" for field in plain)
    # Native sidecars use ASCII JSON. Six-byte escapes (or twelve for a surrogate
    # pair) can triple the UTF-8 size. The exact wire limit still applies on capture.
    metadata_size = "+".join("COALESCE(" + size.format(col) + ",0)" for col, _, _ in _WORKSPACE_ARTIFACT_JSON_FIELDS)
    lock = " FOR UPDATE OF w,a" if postgres else ""
    tenant = " AND w.client_id=?" if postgres else ""
    owner = db.owner_user_id
    params = [native_id, ws, owner, owner] if postgres else [native_id, ws, owner]
    mapping = ""
    if portable_id is not None:
        # The page was reserved before these locks. Recheck the portable
        # identity in the same snapshot to exclude a reused native ID.
        mapping = """ AND EXISTS(SELECT 1 FROM research_studio_items i
                     WHERE i.owner_id=? AND i.portable_id=? AND i.native_workspace=a.workspace_id
                       AND i.native_id=a.id)"""
        params.extend((owner, portable_id))
    row = conn.execute(
        f"""SELECT a.* FROM workspace_artifacts a JOIN workspaces w ON w.id=a.workspace_id
           WHERE a.id=? AND a.workspace_id=? AND w.deleted=FALSE {tenant}
             AND a.owner_scope='user' AND (a.owner_id IS NULL OR a.owner_id=?) {mapping}
             AND a.schema_version=1 AND a.status IN ('completed','complete')
             AND a.project_id IS NULL AND a.task_id IS NULL AND a.source_collection_id IS NULL
             AND ({text_size})<=? AND ({metadata_size})<=? {lock}""",  # nosec B608
        (*params, MAX_BYTES, 3 * MAX_BYTES),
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


def _visible(row: dict) -> bool:
    client = row["version_metadata"].get("workspaceClient", {})
    if not isinstance(client, dict):
        raise BookmarkConflict
    return not client.get("removedFromStudio", False)


def _read(db, conn, link, ws, *, files=False, index=None):
    from .research_studio_history import capture_history
    from .research_studio_projection import capture

    uid, workspace = link["portable_id"], link["portable_workspace"]
    extended = bool(link["is_file"])
    if extended and not files:
        raise BookmarkConflict
    payload = None
    descriptor = None
    try:
        if link["native_id"] is None:
            native = None
            record = {"v": 2 if extended else 1, "workspace_id": workspace, "deleted": True, "artifact": None}
        else:
            if link["native_workspace"] != ws:
                raise BookmarkConflict
            native = _native(db, conn, ws, link["native_id"], portable_id=uid)
            if extended != (native["artifact_type"] in FILE_TYPES):
                raise BookmarkConflict
            if extended:
                if _visible(native):
                    descriptor, payload = transfer.resolve(db, conn, native, index=0 if index is not None else None)
                record = capture(db, conn, workspace, native, file=descriptor)
            else:
                record = capture(db, conn, workspace, native)
            if not record["deleted"] and supports_history(record["artifact"]):
                prior = capture_history(db, conn, workspace, native)
                if prior:
                    record["history"] = prior
        validate_record(record, files=files)
        if (record["v"] == 2) != extended:
            raise BookmarkConflict
        if payload is not None:
            if native is None or descriptor is None:
                raise BookmarkConflict
            descriptors = originals(record["artifact"], record.get("history", []))
            if index is None:
                for prior_file in descriptors[1:]:
                    transfer.resolve(db, conn, {**native, "version_metadata": {"studioFile": prior_file}})
            elif index != 0:
                selected, position = transfer.chunk_target(descriptors, index)
                _, payload = transfer.resolve(
                    db, conn, {**native, "version_metadata": {"studioFile": selected}}, index=position
                )
            if index is None and "studioFile" not in native["version_metadata"]:
                transfer.pin_original(conn, db.owner_user_id, uid, native, descriptor, payload)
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
    return {"id": uid, "head": head, "record": record}, native, payload if index is not None else None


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


def _cursor(scope, lower, upper, files):
    return f"{fingerprint([FILE_FEATURE if files else FEATURE, scope, lower, upper])}.{lower}.{upper}"


def scan(
    db: CharactersRAGDB, dataset: str, device: str, epoch: str, after: str | None, limit: int, *, files: bool = False
) -> dict:
    """Read complete outputs within one high-water mark, holding unresolved items individually."""
    if not 1 <= limit <= 100:
        raise ValueError("Invalid Research Studio page size")
    with parents._transaction(db) as conn:
        scope = _scope(db, conn, dataset, device, epoch, files=files)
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
            if not 0 < lower <= upper < 2**63 or _cursor(scope, lower, upper, files) != after:
                raise ValueError("Invalid Research Studio cursor")
        # A pre-files database could reserve an unsupported row and then
        # lose its native ID before any device observed it. There is no
        # portable content to retire and no safe way to infer its class.
        rows = conn.execute(
            _LINKS
            + """ AND i.scan_id>? AND i.scan_id<=? AND (? OR f.portable_id IS NULL)
                   AND (i.native_id IS NOT NULL OR i.current_head IS NOT NULL OR f.portable_id IS NOT NULL)
                   ORDER BY i.scan_id LIMIT ?""",
            (owner, lower, upper, files, limit + 1),
        ).fetchall()
        items, held, last, used = [], 0, lower, 0
        following = None
        for index, link in enumerate(rows):
            if index == limit:
                following = _cursor(scope, last, upper, files)
                break
            try:
                ws = parents._workspace(db, conn, link["portable_workspace"])
                item, _, _ = _read(db, conn, link, ws, files=files)
            except BookmarkConflict:
                held += 1
            else:
                size = len(encoded(item))
                if used and used + size > MAX_BYTES:
                    following = _cursor(scope, last, upper, files)
                    break
                used += size
                _observe(conn, (owner, dataset, device), item)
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
    files: bool = False,
) -> dict:
    """Check an observed ancestor against the current native incarnation for this device."""
    parents._uuid(uid)
    with parents._transaction(db) as conn:
        scope = _scope(db, conn, dataset, device, epoch, files=files)
        link = conn.execute(_LINK, (db.owner_user_id, uid)).fetchone()
        if not link:
            raise BookmarkConflict
        ws = parents._workspace(db, conn, link["portable_workspace"])
        current, _, _ = _read(db, conn, link, ws, files=files)
        if head != current["head"]:
            raise BookmarkConflict
        found = _seen(conn, (db.owner_user_id, dataset, device), uid, ancestor)
        return {**scope, "id": uid, "head": head, "ancestor": ancestor, "descends": found}


def _apply(db, conn, key, uid, expected_head, record, files, payload):
    from .research_studio_history import install_history
    from .research_studio_projection import restore

    workspace = record["workspace_id"]
    ws = parents._workspace(db, conn, workspace)
    link = conn.execute(_LINK, (db.owner_user_id, uid)).fetchone()
    if not link:
        if expected_head is not None or record["deleted"]:
            raise BookmarkConflict
        native_id = str(uuid4())
        data = restore(db, conn, record, native_id=native_id)
        saved = db.workspace_store.add_workspace_artifact(ws, data)
        conn.execute(
            """INSERT INTO research_studio_items(owner_id,portable_id,portable_workspace,native_workspace,native_id)
               VALUES(?,?,?,?,?)""",
            (db.owner_user_id, uid, workspace, ws, native_id),
        )
        if payload is not None:
            conn.execute(
                "INSERT INTO research_studio_file_items(owner_id,portable_id) VALUES(?,?)",
                (db.owner_user_id, uid),
            )
        link = conn.execute(_LINK, (db.owner_user_id, uid)).fetchone()
    else:
        if link["portable_workspace"] != workspace or not _seen(conn, key, uid, expected_head):
            raise BookmarkConflict
        current, native, _ = _read(db, conn, link, ws, files=files)
        if current["head"] != expected_head:
            raise BookmarkConflict
        before = current["record"]
        if before["v"] != record["v"]:
            raise BookmarkConflict
        if before == record:
            return current
        if before["deleted"]:
            raise BookmarkConflict
        if not record["deleted"] and (
            before["artifact"]["artifact_type"] != record["artifact"]["artifact_type"]
            or supports_history(before["artifact"]) != supports_history(record["artifact"])
        ):
            raise BookmarkConflict
        updates = restore(db, conn, record, native_id=native["id"], previous=native)
        saved = db.workspace_store.update_workspace_artifact(
            ws, native["id"], updates, expected_version=native["version"], record_studio_history=False
        )
    if payload is not None:
        for descriptor, body in payload:
            transfer.install(conn, db.owner_user_id, ws, link["native_id"], descriptor, body)
    install_history(db, conn, workspace, saved, record.get("history", []))
    item, _, _ = _read(db, conn, link, ws, files=files)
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
    files: bool = False,
) -> dict:
    """Commit the native Studio version and its exact conditional retry receipt together."""
    parents._uuid(uid)
    parents._uuid(mutation)
    validate_record(record, files=files)
    intent = fingerprint([epoch, uid, expected_head, record])
    with parents._transaction(db) as conn:
        scope = _scope(db, conn, dataset, device, epoch, files=files)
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
        payload = None
        try:
            if record["v"] == 2 and not record["deleted"]:
                binding = transfer.binding(epoch, record["workspace_id"], uid, expected_head, file_manifest(record))
                payload = transfer.consume(conn, (*key, mutation), binding, record)
            item = _apply(db, conn, key, uid, expected_head, record, files, payload)
        except (ConflictError, InputError, ValueError) as exc:
            raise BookmarkConflict from exc
        _observe(conn, key, item)
        conn.execute(
            """INSERT INTO research_studio_receipts(owner_id,dataset_id,device_id,mutation_id,request_hash,accepted_head)
               VALUES(?,?,?,?,?,?)""",
            (*key, mutation, intent, item["head"]),
        )
        if payload is not None:
            transfer.finish(conn, (*key, mutation), binding, payload)
        return {**scope, **item}


def _file_parent(db, conn, key, workspace, uid, head, index) -> tuple[dict | None, bytes | None]:
    ws = parents._workspace(db, conn, workspace)
    link = conn.execute(_LINK, (db.owner_user_id, uid)).fetchone()
    if not link and head is None:
        return None, None
    if not link or not link["is_file"] or link["portable_workspace"] != workspace or not _seen(conn, key, uid, head):
        raise BookmarkConflict
    item, _, data = _read(db, conn, link, ws, files=True, index=index)
    if item["head"] != head or item["record"]["deleted"]:
        raise BookmarkConflict
    return item["record"]["artifact"], data


def upload(
    db: CharactersRAGDB,
    *,
    dataset_id: str,
    device_id: str,
    owner_epoch: str,
    workspace_id: str,
    id: str,
    descriptor: dict,
    mutation_id: str,
    expected_head: str | None,
    index: int,
    data_base64: str,
    quota: int | None = None,
) -> None:
    """Admit one chunk to the enrolled device's exact pending write."""
    for value in (workspace_id, id, mutation_id):
        parents._uuid(value)
    with parents._transaction(db) as conn:
        _scope(db, conn, dataset_id, device_id, owner_epoch, files=True)
        key = (db.owner_user_id, dataset_id, device_id)
        data = transfer.decode(descriptor, index, data_base64)
        intent = transfer.binding(owner_epoch, workspace_id, id, expected_head, descriptor)
        if transfer.replay(conn, (*key, mutation_id), intent, index, data):
            return
        previous, _ = _file_parent(db, conn, key, workspace_id, id, expected_head, 0)
        if previous is not None:
            transfer.manifest_files(descriptor, previous["artifact_type"])
        transfer.stage(conn, (*key, mutation_id), intent, index, data, quota)


def download(
    db: CharactersRAGDB,
    *,
    dataset_id: str,
    device_id: str,
    owner_epoch: str,
    workspace_id: str,
    id: str,
    head: str,
    index: int,
) -> bytes:
    """Read a live chunk only through the exact current revision seen by this device."""
    parents._uuid(workspace_id)
    parents._uuid(id)
    with parents._transaction(db) as conn:
        _scope(db, conn, dataset_id, device_id, owner_epoch, files=True)
        key = (db.owner_user_id, dataset_id, device_id)
        _, data = _file_parent(db, conn, key, workspace_id, id, head, index)
        if data is None:
            raise BookmarkConflict
        return data


def _current_file(db, conn, workspace, artifact, version):
    try:
        row = _native(db, conn, workspace, artifact)
        if row["artifact_type"] not in FILE_TYPES or not _visible(row):
            raise BookmarkSelectionError
        if row["redaction"].get("redacted") or row["redaction"].get("redacted_fields"):
            raise BookmarkSelectionError
    except (ValueError, TypeError, RecursionError) as exc:
        raise BookmarkSelectionError from exc
    if row["version"] != version:
        raise BookmarkConflict
    return row


def _create_presentation(db: CharactersRAGDB, workspace: str, artifact: str, filename: str, data: bytes) -> dict:
    """A fresh UUID publishes a complete workspace draft without creating a Slides record."""
    key = UUID(artifact)
    if key.version != 4 or str(key) != artifact:
        raise ValueError("A new project requires a fresh UUID")
    title, descriptor = describe_project(filename, data)
    with parents._transaction(db) as conn:
        postgres = db.backend_type == BackendType.POSTGRESQL
        owner_lock = " AND w.client_id=? FOR UPDATE" if postgres else ""
        params = (workspace, db.owner_user_id) if postgres else (workspace,)
        parent = conn.execute(
            f"SELECT w.id FROM workspaces w WHERE w.id=? AND {parents._ELIGIBLE}{owner_lock}",  # nosec B608 - fixed predicates
            params,
        ).fetchone()
        if parent is None:
            raise BookmarkSelectionError
        if conn.execute("SELECT 1 FROM workspace_artifacts WHERE id=?", (artifact,)).fetchone():
            raise BookmarkConflict
        result = db.workspace_store.add_workspace_artifact(
            workspace,
            {
                "id": artifact,
                "artifact_type": "slides",
                "title": title,
                "content": "",
                "content_type": "application/json",
                "status": "completed",
                "owner_id": db.owner_user_id,
                "version_metadata": {
                    "workspaceClient": {"schemaVersion": 1, "id": artifact, "data": {}},
                    "studioFile": descriptor,
                },
            },
        )
        transfer.install(conn, db.owner_user_id, workspace, artifact, descriptor, data)
        return result


def save_native_file(
    db: CharactersRAGDB, workspace: str, artifact: str, version: int, filename: str, data: bytes
) -> dict:
    """Attach or replace the original under optimistic locking, preserving authored metadata."""
    from .research_studio_projection import native_file_updates

    if type(version) is not int or version < 0:
        raise ValueError("Invalid project version")
    if version == 0:
        return _create_presentation(db, workspace, artifact, filename, data)
    with parents._transaction(db) as conn:
        row = _current_file(db, conn, workspace, artifact, version)
        if row["review_state"] != "draft":
            raise BookmarkConflict
        descriptor = describe_file(row["artifact_type"], filename, data)
        if row["artifact_type"] == "slides":
            metadata = row["version_metadata"]
            client = metadata.get("workspaceClient", {})
            # A card can also be awaiting its very first file. Only resolve
            # a prior project when it has an original or a pinned Slides source.
            if "studioFile" in metadata or "presentationId" in client or "presentationVersion" in client:
                original, previous = transfer.resolve(db, conn, row)
                is_project = original["mime_type"] == "application/json"
                if is_project != (descriptor["mime_type"] == "application/json"):
                    raise ValueError("Keep the presentation history on its own card")
                if is_project:
                    revised = revise_deck(previous, data)
                    if revised is not data:
                        data = revised
                        descriptor = describe_file("slides", filename, data)
        transfer.install(conn, db.owner_user_id, workspace, artifact, descriptor, data)
        updates = native_file_updates(db, row, descriptor)
        return db.workspace_store.update_workspace_artifact(workspace, artifact, updates, expected_version=version)


def read_native_file(db: CharactersRAGDB, workspace: str, artifact: str, version: int) -> tuple[dict, bytes]:
    """Verify the latest non-removed artifact before serving its original to the owner."""
    with parents._transaction(db) as conn:
        row = _current_file(db, conn, workspace, artifact, version)
        return transfer.resolve(db, conn, row)
