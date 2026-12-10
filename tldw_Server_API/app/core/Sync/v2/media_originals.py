"""Manual Library original exchange through the authenticated per-user native Media owner."""

from __future__ import annotations

import asyncio
import hashlib
import json
import stat
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from tempfile import TemporaryFile
from uuid import uuid4

from fastapi import HTTPException

from tldw_Server_API.app.core.Storage.storage_interface import StorageError

from .media_original_contract import attachment_identity, fingerprint, validate_record

DOMAIN = "media.item"
FEATURE = "media_managed_originals_v1"


def available(service, dataset=None) -> bool:
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
    from tldw_Server_API.app.core.DB_Management.media_db.runtime import defaults
    from tldw_Server_API.app.core.DB_Management.media_db.schema.postgres_managed_originals import ready
    from tldw_Server_API.app.core.Storage import get_storage_backend

    settings = service.settings
    if (
        service.blob_store is None
        or not settings.supports_attachments
        or not settings.supports_resumable_upload
        or not settings.supports_resumable_download
        or not settings.supports_chunk_checksums
        or not settings.server_trusted_encryption.ready
        or "server_trusted_v1" not in settings.encryption_policies
        or DOMAIN not in settings.supported_domains
    ):
        return False
    try:
        get_storage_backend()
        if defaults.postgres_content_mode and not ready(defaults.ensure_content_backend_loaded()):
            return False
    except (OSError, ValueError, RuntimeError, DatabaseError):
        return False
    return dataset is None or (
        dataset.scope_type == "personal"
        and dataset.encryption_policy == "server_trusted_v1"
        and dataset.metadata.get("default_personal") is True
        and dataset.metadata.get("client_family") == "chatbook"
    )


def check_binding(service, user: str, dataset: str, device: str):
    registered = service._require_registered_device(user, device)
    selected = service._require_dataset_access(user_id=user, dataset_id=dataset)
    default = service._profile_manager()._default_personal_dataset(user)
    if (
        registered.status != "active"
        or registered.client_type != "chatbook"
        or default is None
        or default.dataset_id != dataset
        or not available(service, selected)
    ):
        raise HTTPException(403, "Library original exchange is unavailable for this device.")
    return selected


def enable_domain(service, user: str, dataset: str, device: str):
    """Add one domain under the dataset lock, preserving every other domain and device setting."""
    check_binding(service, user, dataset, device)
    store = service.store.db
    with store.backend.transaction() as conn:
        row = store._require_dataset_owner_for_update(dataset, user, connection=conn)
        metadata = json.loads(row["metadata_json"])
        if (
            row["encryption_policy"] != "server_trusted_v1"
            or row["archived_at"]
            or metadata.get("default_personal") is not True
        ):
            raise HTTPException(403, "Library original exchange is unavailable.")
        domains = json.loads(row["domain_set_json"])
        if DOMAIN not in domains:
            store.execute(
                "UPDATE sync_datasets SET domain_set_json=? WHERE dataset_id=?",
                (json.dumps([*domains, DOMAIN]), dataset),
                connection=conn,
            )


class _PostgresSession:
    """Use the native Media connection adapter and enforce the same actor as the request."""

    def __init__(self, db, raw, user):
        self.db, self.raw = db, raw
        if raw.execute("SELECT current_setting('app.current_user_id',true) AS actor").fetchone()["actor"] != user:
            raise HTTPException(403, "Library owner and content session differ.")
        raw.execute("SELECT pg_advisory_xact_lock(hashtextextended('tldw-media-original/'||%s,0))", (user,))

    def execute(self, sql, params=()):
        return self.db._execute_with_connection(self.raw, sql, params)


def database_ready(db) -> bool:
    from tldw_Server_API.app.core.DB_Management.media_db.schema.postgres_managed_originals import ready

    return db.backend_type.name == "SQLITE" or (db.backend_type.name == "POSTGRESQL" and ready(db.backend))


@contextmanager
def owner_session(db, user):
    with db.transaction() as raw:
        yield _PostgresSession(db, raw, user) if db.backend_type.name == "POSTGRESQL" else raw


def enable_owner(db, user: str, dataset: str, device: str):
    """Enroll this device and capture existing rows before future native writes."""
    if db.backend_type.name == "POSTGRESQL":
        with owner_session(db, user) as conn:
            if not conn.execute("SELECT media_original_enable_v1(?,?)", (dataset, device)).fetchone()[0]:
                raise HTTPException(409, "Library original owner already has a different home.")
        return
    with db.transaction() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS media_original_enrollments(
            user_id TEXT NOT NULL,dataset TEXT NOT NULL,device TEXT NOT NULL,PRIMARY KEY(user_id,dataset,device))""")
        if conn.execute(
            "SELECT 1 FROM media_original_enrollments WHERE user_id<>? OR dataset<>?", (user, dataset)
        ).fetchone():
            raise HTTPException(409, "Library original owner already has a different home.")
        first = not conn.execute("SELECT 1 FROM media_original_enrollments LIMIT 1").fetchone()
        conn.execute("INSERT OR IGNORE INTO media_original_enrollments VALUES(?,?,?)", (user, dataset, device))
        if not first:
            return
        conn.execute("""CREATE TABLE media_original_events(seq INTEGER PRIMARY KEY AUTOINCREMENT,media_uuid TEXT NOT NULL,
                     personal INTEGER NOT NULL DEFAULT 1, purged INTEGER NOT NULL DEFAULT 0)""")
        conn.execute("CREATE INDEX media_original_events_object ON media_original_events(media_uuid,seq DESC)")
        conn.execute("""CREATE TABLE media_original_writes(device TEXT NOT NULL,mutation TEXT NOT NULL,
                     proof TEXT NOT NULL,entry TEXT NOT NULL,PRIMARY KEY(device,mutation))""")
        conn.execute(
            """INSERT INTO media_original_events(media_uuid)
            SELECT uuid FROM Media WHERE visibility='personal' AND org_id IS NULL AND team_id IS NULL
            AND system_operation_id IS NULL AND (owner_user_id IS NULL OR CAST(owner_user_id AS TEXT)=?) ORDER BY id""",
            (user,),
        )
        # The owner predicate is derived from a private enrollment row, never from a remote locator.
        personal = """NEW.visibility='personal' AND NEW.team_id IS NULL AND NEW.org_id IS NULL
            AND NEW.system_operation_id IS NULL AND (NEW.owner_user_id IS NULL OR EXISTS
            (SELECT 1 FROM media_original_enrollments WHERE user_id=CAST(NEW.owner_user_id AS TEXT)))"""
        conn.execute(f"""CREATE TRIGGER media_original_insert AFTER INSERT ON Media WHEN {personal} BEGIN
            INSERT INTO media_original_events(media_uuid) VALUES(NEW.uuid); END""")  # nosec B608
        conn.execute(f"""CREATE TRIGGER media_original_update AFTER UPDATE OF title,type,author,is_trash,deleted,
            visibility,org_id,team_id,owner_user_id,system_operation_id ON Media
            WHEN (NEW.title,NEW.type,NEW.author,NEW.is_trash,NEW.deleted,NEW.visibility,NEW.org_id,NEW.team_id,NEW.owner_user_id,NEW.system_operation_id)
            IS NOT (OLD.title,OLD.type,OLD.author,OLD.is_trash,OLD.deleted,OLD.visibility,OLD.org_id,OLD.team_id,OLD.owner_user_id,OLD.system_operation_id)
            AND (({personal}) OR ({personal.replace("NEW.", "OLD.")}))
            BEGIN INSERT INTO media_original_events(media_uuid,personal) VALUES(NEW.uuid,({personal})); END""")  # nosec B608
        conn.execute("""CREATE TRIGGER media_original_purge BEFORE DELETE ON Media
            WHEN EXISTS (SELECT 1 FROM media_original_events WHERE media_uuid=OLD.uuid AND personal=1)
            BEGIN INSERT INTO media_original_events(media_uuid,purged) VALUES(OLD.uuid,1); END""")
        for event, ref in (("INSERT", "NEW"), ("UPDATE", "NEW"), ("DELETE", "OLD")):
            conn.execute(f"""CREATE TRIGGER media_original_file_{event.lower()} AFTER {event} ON MediaFiles
                WHEN {ref}.file_type='original' AND NOT EXISTS (SELECT 1 FROM MediaFiles newer
                WHERE newer.media_id={ref}.media_id AND newer.file_type='original' AND NOT newer.deleted AND newer.id>{ref}.id)
                BEGIN INSERT INTO media_original_events(media_uuid)
                SELECT m.uuid FROM Media m WHERE m.id={ref}.media_id AND m.visibility='personal'
                AND m.org_id IS NULL AND m.team_id IS NULL AND m.system_operation_id IS NULL
                AND (m.owner_user_id IS NULL OR EXISTS(SELECT 1 FROM media_original_enrollments
                WHERE user_id=CAST(m.owner_user_id AS TEXT))); END""")  # nosec B608


def device_selected(conn, user, dataset, device) -> bool:
    return bool(
        (
            isinstance(conn, _PostgresSession)
            or conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='media_original_enrollments'"
            ).fetchone()
        )
        and conn.execute(
            "SELECT 1 FROM media_original_enrollments WHERE user_id=? AND dataset=? AND device=?",
            (user, dataset, device),
        ).fetchone()
    )


def storage_for(user: str, media_id: int, uid: str, key: str):
    """Resolve only a product-owned key belonging to this user and the named catalog row."""
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.Storage import FileSystemStorage, get_storage_backend

    if not isinstance(key, str) or "\\" in key or "\x00" in key:
        raise ValueError("Unowned original file")
    parts = PurePosixPath(key).parts
    if "/".join(parts) != key or any(p in (".", "..") for p in parts):
        raise ValueError("Unowned original file")
    if len(parts) == 4 and parts[:2] == (user, "media") and parts[2] in (str(media_id), "sync-" + uid):
        storage = get_storage_backend()
    elif len(parts) == 3 and parts[:2] == ("imported_media", f"media_{media_id}"):
        storage = FileSystemStorage(DatabasePaths.resolve_user_base_directory(user))
    else:
        raise ValueError("Unowned original file")
    # Native path keys never traverse a link to another row or another tenant.
    if isinstance(storage, FileSystemStorage):
        candidate = storage.base_path.joinpath(*parts)
        if candidate.resolve() != candidate:
            raise ValueError("Unowned original file")
    return storage


async def _registered_chunks(storage, key):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.path_utils import open_registered_file

    handle = await asyncio.to_thread(open_registered_file, Path(key), storage.base_path)
    if handle is None:
        raise FileNotFoundError("The registered Library original is unavailable")
    with handle:
        while chunk := await asyncio.to_thread(handle.read, 256 * 1024):
            yield chunk


def _entry(conn, user: str, uid: str):
    event = conn.execute(
        "SELECT seq,personal,purged FROM media_original_events WHERE media_uuid=? ORDER BY seq DESC LIMIT 1", (uid,)
    ).fetchone()
    if event is None:
        return None
    seq = event["seq"]
    row = conn.execute(
        """SELECT * FROM Media WHERE uuid=? AND COALESCE(visibility,'personal')='personal' AND org_id IS NULL AND team_id IS NULL
                      AND system_operation_id IS NULL AND (CAST(owner_user_id AS TEXT)=? OR
                      (owner_user_id IS NULL AND (? OR client_id=?)))""",
        (uid, user, not isinstance(conn, _PostgresSession), user),
    ).fetchone()
    if not event["personal"]:
        return None
    if row is None or row["deleted"]:
        if row is None and not event["purged"]:
            return None
        record = {"media_uuid": uid, "state": "purged"}
        key = None
    else:
        file = conn.execute(
            """SELECT * FROM MediaFiles WHERE media_id=? AND file_type='original' AND NOT deleted
                            ORDER BY id DESC LIMIT 1""",
            (row["id"],),
        ).fetchone()
        if file is None:
            return None
        mime = file["mime_type"] or "application/octet-stream"
        digest = "sha256:" + str(file["checksum"] or "").removeprefix("sha256:")
        original = {
            "filename": file["original_filename"],
            "content_type": mime,
            "size_bytes": file["file_size"],
            "payload_hash": digest,
            "attachment_id": attachment_identity(uid, digest, mime),
        }
        record = {
            "media_uuid": uid,
            "state": "trash" if row["is_trash"] else "active",
            "title": row["title"],
            "author": row["author"] or None,
            "media_type": row["type"],
            "original": original,
        }
        key = file["storage_path"]
        storage = storage_for(user, row["id"], uid, key)
        try:
            status = (storage.base_path / key).stat()
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1 or status.st_size != original["size_bytes"]:
            return None
    validate_record(record)
    entry = {"seq": seq, "record": record}
    return {**entry, "head": fingerprint(entry)}, key, row["id"] if row else None


def inventory(db, user: str, dataset: str, device: str, *, after: int, limit: int):
    with owner_session(db, user) as conn:
        if not device_selected(conn, user, dataset, device):
            raise HTTPException(403, "This device has not enabled Library originals.")
        frontier = conn.execute("SELECT COALESCE(MAX(seq),0) FROM media_original_events").fetchone()[0]
        if after > frontier:
            raise HTTPException(409, "The Library owner history is behind this device.")
        rows = conn.execute(
            """SELECT max(seq) AS s,media_uuid FROM media_original_events GROUP BY media_uuid
                            HAVING max(seq)>? ORDER BY s LIMIT ?""",
            (after, limit),
        ).fetchall()
        items, incomplete = [], []
        for row in rows:
            try:
                entry = _entry(conn, user, row["media_uuid"])
            except (ValueError, TypeError):
                entry = None
            if entry is not None:
                items.append(entry[0])
            else:
                incomplete.append(row["media_uuid"])
        cursor = rows[-1]["s"] if rows else frontier
        return {
            "feature": FEATURE,
            "user_id": user,
            "dataset_id": dataset,
            "device_id": device,
            "items": items,
            "next_cursor": cursor,
            "has_more": cursor < frontier,
            "incomplete": len(incomplete),
            "incomplete_ids": incomplete,
            "frontier": frontier,
        }


def _selected_entry(db, user, dataset, device, uid):
    with owner_session(db, user) as conn:
        if not device_selected(conn, user, dataset, device):
            raise HTTPException(403, "Library original selection is missing.")
        return _entry(conn, user, uid)


async def repair_registered_descriptors(db, user, dataset, device, after, limit):
    """Complete older owned registrations from the actual first-party storage stream."""
    with owner_session(db, user) as conn:
        if not device_selected(conn, user, dataset, device):
            raise HTTPException(403, "Library original selection is missing.")
        rows = conn.execute(
            """WITH page AS (SELECT media_uuid,max(seq) AS seq FROM media_original_events
            GROUP BY media_uuid HAVING max(seq)>? ORDER BY seq LIMIT ?)
            SELECT m.id AS mid,m.uuid AS uid,f.* FROM page JOIN Media m ON m.uuid=page.media_uuid
            JOIN MediaFiles f ON f.id=(SELECT max(id) FROM MediaFiles WHERE media_id=m.id AND NOT deleted AND file_type='original')
            WHERE NOT m.deleted AND COALESCE(m.visibility,'personal')='personal' AND m.org_id IS NULL AND m.team_id IS NULL AND m.system_operation_id IS NULL
            AND (CAST(m.owner_user_id AS TEXT)=? OR (m.owner_user_id IS NULL AND (? OR m.client_id=?)))
            AND (f.checksum IS NULL OR f.checksum='' OR f.file_size IS NULL)""",
            (after, limit, user, not isinstance(conn, _PostgresSession), user),
        ).fetchall()
    for row in rows:
        try:
            storage = storage_for(user, row["mid"], row["uid"], row["storage_path"])
            size = 0
            digest = hashlib.sha256()
            async for chunk in _registered_chunks(storage, row["storage_path"]):
                digest.update(chunk)
                size += len(chunk)
            if (row["checksum"] and row["checksum"].removeprefix("sha256:") != digest.hexdigest()) or (
                row["file_size"] is not None and row["file_size"] != size
            ):
                continue
            with owner_session(db, user) as conn:
                conn.execute(
                    """UPDATE MediaFiles SET checksum=?,file_size=?,version=version+1,last_modified=?
                    WHERE id=? AND version=? AND storage_path=? AND NOT deleted""",
                    (
                        digest.hexdigest(),
                        size,
                        db._get_current_utc_timestamp_str(),
                        row["id"],
                        row["version"],
                        row["storage_path"],
                    ),
                )
        except (OSError, ValueError, StorageError):
            continue


async def capture(service, db, user, dataset, device, uid, head):
    from .product_blobs import publish_product_blob

    check_binding(service, user, dataset, device)
    selected = _selected_entry(db, user, dataset, device, uid)
    if selected is None or selected[0]["head"] != head:
        raise HTTPException(409, "Library original changed.")
    entry, key, mid = selected
    if key is None:
        return entry
    original = entry["record"]["original"]
    storage = storage_for(user, mid, uid, key)
    with TemporaryFile() as spool:
        size = 0
        digest = hashlib.sha256()
        async for chunk in _registered_chunks(storage, key):
            size += len(chunk)
            if size > original["size_bytes"]:
                raise HTTPException(409, "Library original failed integrity verification.")
            digest.update(chunk)
            spool.write(chunk)
        if size != original["size_bytes"] or "sha256:" + digest.hexdigest() != original["payload_hash"]:
            raise HTTPException(409, "Library original failed integrity verification.")
        spool.seek(0)
        await asyncio.to_thread(
            publish_product_blob,
            service,
            spool,
            user_id=user,
            dataset_id=dataset,
            domain=DOMAIN,
            entity_id=uid,
            **{k: original[k] for k in ("attachment_id", "content_type", "size_bytes", "payload_hash")},
        )
    check_binding(service, user, dataset, device)
    current = _selected_entry(db, user, dataset, device, uid)
    if current is None or current[0]["head"] != head:
        raise HTTPException(409, "Library original changed during capture.")
    return entry


def _check_write(conn, user, dataset, device, mutation, proof, uid, expected):
    if not device_selected(conn, user, dataset, device):
        raise HTTPException(403, "This device has not enabled Library originals.")
    saved = conn.execute(
        "SELECT proof,entry FROM media_original_writes WHERE device=? AND mutation=?", (device, mutation)
    ).fetchone()
    if saved:
        if saved["proof"] != proof:
            raise HTTPException(409, "Library mutation identity was reused.")
        return json.loads(saved["entry"])
    current = _entry(conn, user, uid)
    exists = conn.execute("SELECT 1 FROM Media WHERE uuid=?", (uid,)).fetchone()
    if (current is None and (expected is not None or exists)) or (
        current is not None and current[0]["head"] != expected
    ):
        raise HTTPException(409, "Library record changed on another device.")
    if current and current[0]["record"]["state"] == "purged":
        raise HTTPException(409, "Library identity was permanently deleted.")
    return None


async def apply_write(service, db, user, dataset, device, mutation, record, expected, upload_id):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.persistence import cleanup_superseded_original_files
    from tldw_Server_API.app.core.Storage import get_storage_backend

    from .product_blobs import require_product_blob

    check_binding(service, user, dataset, device)
    validate_record(record)
    uid, state = record["media_uuid"], record["state"]
    proof = fingerprint({"record": record, "expected_head": expected})
    with owner_session(db, user) as conn:
        previous = _check_write(conn, user, dataset, device, mutation, proof, uid, expected)
        if previous is not None:
            return previous
        current = _entry(conn, user, uid)
    original = record.get("original")
    storage = get_storage_backend()
    path = None
    changed_original = original is not None and (current is None or current[0]["record"].get("original") != original)
    if original is not None:
        fields = {k: original[k] for k in ("attachment_id", "content_type", "size_bytes", "payload_hash")}
        require_product_blob(
            service, user_id=user, dataset_id=dataset, domain=DOMAIN, entity_id=uid, upload_id=upload_id, **fields
        )
        if changed_original:
            from tldw_Server_API.app.core.config import usage_quotas_enabled

            if usage_quotas_enabled():
                from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService

                allowed, _ = await StorageQuotaService().check_quota(int(user), original["size_bytes"])
                if not allowed:
                    raise HTTPException(413, "Library original exceeds the native storage quota.")
            with TemporaryFile() as spool:
                size = 0
                digest = hashlib.sha256()
                for chunk in service.iter_blob_bytes(
                    user_id=user, dataset_id=dataset, attachment_id=original["attachment_id"]
                ):
                    size += len(chunk)
                    if size > original["size_bytes"]:
                        raise HTTPException(409, "Media upload exceeds its declared size.")
                    spool.write(chunk)
                    digest.update(chunk)
                if size != original["size_bytes"] or "sha256:" + digest.hexdigest() != original["payload_hash"]:
                    raise HTTPException(409, "Media upload failed verification.")
                spool.seek(0)
                # A private per-parent storage key lets us stage before making a new Media row visible.
                filename = "original-" + uuid4().hex
                storage_for(user, 0, uid, f"{user}/media/sync-{uid}/{filename}")
                path = await storage.store(user, "sync-" + uid, filename, spool, original["content_type"])
    committed = False
    try:
        if path:
            stored_digest, stored_size = hashlib.sha256(), 0
            async for chunk in _registered_chunks(storage, path):
                stored_digest.update(chunk)
                stored_size += len(chunk)
                if stored_size > original["size_bytes"]:
                    raise HTTPException(409, "Native file storage verification failed.")
            if (
                stored_size != original["size_bytes"]
                or "sha256:" + stored_digest.hexdigest() != original["payload_hash"]
            ):
                raise HTTPException(409, "Native file storage verification failed.")
        check_binding(service, user, dataset, device)
        with owner_session(db, user) as conn:
            previous = _check_write(conn, user, dataset, device, mutation, proof, uid, expected)
            if previous is not None:
                return previous
            row = conn.execute("SELECT * FROM Media WHERE uuid=?", (uid,)).fetchone()
            now = db._get_current_utc_timestamp_str()
            if state == "purged":
                if row is not None and isinstance(conn, _PostgresSession):
                    # A personal runtime cannot UPDATE a live Media row into the hidden
                    # soft-deleted state. Confirmed permanent removal uses its normal
                    # DELETE authority. The owner event survives the native FK cascades.
                    conn.execute(
                        """DELETE FROM Media WHERE id=? AND uuid=? AND COALESCE(visibility,'personal')='personal'
                        AND org_id IS NULL AND team_id IS NULL AND system_operation_id IS NULL
                        AND COALESCE(CAST(owner_user_id AS TEXT),client_id)=?""",
                        (row["id"], uid, user),
                    )
                elif row is not None:
                    db.soft_delete_media(row["id"])
                else:
                    if isinstance(conn, _PostgresSession):
                        conn.execute(
                            """WITH revision AS (UPDATE media_original_homes SET revision=revision+1
                               WHERE owner_id=? RETURNING revision) INSERT INTO media_original_log
                               SELECT ?,revision,?,TRUE,TRUE FROM revision""",
                            (user, user, uid),
                        )
                    else:
                        conn.execute("INSERT INTO media_original_events(media_uuid,purged) VALUES(?,1)", (uid,))
            else:
                if row is None:
                    created = conn.execute(
                        """INSERT INTO Media(uuid,url,title,type,author,content,content_hash,
                        ingestion_date,last_modified,client_id,owner_user_id,visibility,is_trash,trash_date)
                        VALUES(?,?,?,?,?,'',?,?,?,?,?,'personal',?,?) RETURNING id""",
                        (
                            uid,
                            "local://managed-original/" + uid,
                            record["title"],
                            record["media_type"],
                            record["author"],
                            hashlib.sha256(b"").hexdigest(),
                            now,
                            now,
                            db.client_id,
                            int(user),
                            state == "trash",
                            now if state == "trash" else None,
                        ),
                    )
                    mid = created.fetchone()[0]
                    db._update_fts_media(getattr(conn, "raw", conn), mid, record["title"], "")
                else:
                    mid = row["id"]
                    conn.execute(
                        """UPDATE Media SET title=?,type=?,author=?,is_trash=?,trash_date=?,version=version+1,
                        last_modified=? WHERE id=?""",
                        (
                            record["title"],
                            record["media_type"],
                            record["author"],
                            state == "trash",
                            now if state == "trash" else None,
                            now,
                            mid,
                        ),
                    )
                    if row["title"] != record["title"]:
                        db._update_fts_media(
                            getattr(conn, "raw", conn),
                            mid,
                            record["title"],
                            row["content"],
                            old_title=row["title"],
                            old_content=row["content"],
                        )
                if changed_original:
                    db.insert_media_file(
                        mid,
                        "original",
                        path,
                        original_filename=original["filename"],
                        mime_type=original["content_type"],
                        file_size=original["size_bytes"],
                        checksum=original["payload_hash"][7:],
                    )
            selected = _entry(conn, user, uid)
            if selected is None or selected[0]["record"] != record:
                raise HTTPException(409, "Native Media could not publish this original.")
            response = selected[0]
            conn.execute(
                "INSERT INTO media_original_writes VALUES(?,?,?,?)", (device, mutation, proof, json.dumps(response))
            )
        committed = True
    finally:
        if path and not committed:
            await storage.delete(path)
    if path and current:
        await cleanup_superseded_original_files(db, storage, mid, user_id=user, owner_uuid=uid)
    return response
