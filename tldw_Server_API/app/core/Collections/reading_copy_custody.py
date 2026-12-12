"""The explicitly kept native archive of a Reading List item."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from typing import BinaryIO
from uuid import UUID, uuid4

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.exceptions import StoragePathValidationError
from tldw_Server_API.app.core.Sync.v2.blob_store import (
    STREAM_CHUNK_SIZE,
    SyncBlobStoreError,
    _open_directory_chain,
    _open_target_at,
    _publish_native_file_at,
    _temporary_file_at,
    _verify_open_blob,
)
from tldw_Server_API.app.core.Sync_Contracts.reading_content import valid_copy_fields
from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc


class CopyUnavailable(ValueError):
    """The selected native archive cannot supply the advertised bytes."""


class CopyQuotaExceeded(ValueError):
    """The native archive or the user's configured transfer quota is full."""


def describe(payload: bytes, media_type: str) -> dict:
    """Record the identity of bytes written by an ordinary archive operation."""
    return {"media_type": media_type, "size": len(payload), "digest": "sha256:" + hashlib.sha256(payload).hexdigest()}


def _fields(record: dict) -> dict:
    return {key: record[key] for key in ("media_type", "size", "digest")}


def _metadata(raw: str | None) -> dict:
    try:
        parsed = json.loads(raw or "{}")
    except (TypeError, ValueError, RecursionError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _item_metadata(db, conn, item_id: int) -> dict:
    row = db.backend.execute(
        "SELECT metadata_json FROM content_items WHERE user_id=? AND id=? AND origin='reading'",
        (db.user_id, item_id),
        connection=conn,
    ).first
    if row is None:
        raise CopyUnavailable
    return _metadata(row["metadata_json"])


def _set_metadata(db, conn, item_id: int, metadata: dict) -> None:
    db.backend.execute(
        "UPDATE content_items SET metadata_json=? WHERE user_id=? AND id=? AND origin='reading'",
        (json.dumps(metadata, ensure_ascii=False), db.user_id, item_id),
        connection=conn,
    )


def explicit_archive_id(metadata: dict) -> int | None:
    """Identify the native output selected explicitly by this Reading List item."""
    output_id = metadata.get("kept_archive_output_id")
    # Older saves already persisted the explicit choice and the archive it produced.
    if output_id is None and metadata.get("archive_mode") == "always" and metadata.get("has_archive_copy") is True:
        output_id = metadata.get("archive_output_id")
    return output_id if type(output_id) is int and output_id > 0 else None


def _archive(db, conn, item_id: int, metadata: dict):
    output_id = explicit_archive_id(metadata)
    if output_id is None:
        return None
    try:
        row = db.get_output_artifact(output_id, connection=conn)
    except KeyError:
        return None
    details = _metadata(row.metadata_json)
    if row.type != "reading_archive" or type(details.get("item_id")) is not int or details["item_id"] != item_id:
        return None
    return row


@contextmanager
def _output_directory(db):
    outputs = DatabasePaths.get_user_outputs_dir(int(db.user_id))
    with _open_directory_chain(outputs.parent, (outputs.name,), create=False) as directory:
        yield directory


def _open_archive(db, row) -> BinaryIO:
    try:
        name = db.resolve_output_storage_path(row.storage_path)
        with _output_directory(db) as directory:
            return _open_target_at(directory, name)
    except (OSError, ValueError, StoragePathValidationError) as exc:
        raise CopyUnavailable from exc


def _descriptor(fields) -> dict | None:
    if isinstance(fields, dict) and fields.keys() == {"media_type", "size", "digest"}:
        try:
            return fields if valid_copy_fields(fields) else None
        except UnicodeError:
            pass
    return None


def _archive_fields(db, conn, row) -> dict | None:
    if row is None:
        return None
    metadata = _metadata(row.metadata_json)
    if "archive_identity" in metadata:
        return _descriptor(metadata["archive_identity"])
    legacy_type = {"html": "text/html", "md": "text/markdown"}.get(row.format)
    if legacy_type is None:
        return None
    # Preexisting, explicitly kept archives have no recorded digest.
    try:
        with _open_archive(db, row) as source:
            size = os.fstat(source.fileno()).st_size
            hasher = hashlib.sha256()
            for chunk in iter(lambda: source.read(STREAM_CHUNK_SIZE), b""):
                hasher.update(chunk)
    except (OSError, CopyUnavailable):
        return None
    fields = {"media_type": legacy_type, "size": size, "digest": "sha256:" + hasher.hexdigest()}
    metadata["archive_identity"] = fields
    # A concurrent output edit wins over this one-time legacy cache.
    db.backend.execute(
        "UPDATE outputs SET metadata_json=? WHERE user_id=? AND id=? AND metadata_json=? AND deleted=0",
        (json.dumps(metadata), db.user_id, row.id, row.metadata_json),
        connection=conn,
    )
    return fields


def _pending(metadata, archive) -> dict | None:
    pending = metadata.get("pending_kept_archive")
    if isinstance(pending, dict) and "previous" in pending and pending["previous"] == (archive.id if archive else None):
        fields = _descriptor(pending.get("record"))
        token = pending.get("token")
        if fields is not None and isinstance(token, str) and len(token) == 32:
            try:
                if UUID(hex=token).hex == token:
                    return pending
            except ValueError:
                pass
    return None


def _project(db, conn, item_id: int, metadata: dict) -> dict | None:
    archive = _archive(db, conn, item_id, metadata)
    pending = _pending(metadata, archive)
    return pending["record"] if pending else _archive_fields(db, conn, archive)


def native_copy(db, conn, item_id: int) -> dict | None:
    """Read the owner descriptor, including an accepted transfer awaiting bytes."""
    return _project(db, conn, item_id, _item_metadata(db, conn, item_id))


def native_copies(db, conn, *, unmapped_dataset: str | None = None) -> Iterator[tuple[str, int, dict]]:
    """Page through candidate archive slots. Existing mappings are read by the ordinary child scan."""
    after = 0
    while True:
        rows = db.backend.execute(
            "SELECT id,metadata_json FROM content_items n WHERE n.user_id=? AND n.origin='reading' AND n.id>? "
            "AND (metadata_json LIKE ? OR metadata_json LIKE ?) AND NOT EXISTS (SELECT 1 FROM reading_content_items m "
            "WHERE m.user_id=n.user_id AND m.dataset_id=? AND m.kind='kept_copy' AND m.native_key=CAST(n.id AS TEXT)) "
            "ORDER BY id LIMIT 64",
            (db.user_id, after, "%archive_output_id%", "%pending_kept_archive%", unmapped_dataset),
            connection=conn,
        ).rows
        if not rows:
            return
        for row in rows:
            fields = _project(db, conn, row["id"], _metadata(row["metadata_json"]))
            if fields is not None:
                yield str(row["id"]), row["id"], fields
        after = rows[-1]["id"]


def expect_copy(db, conn, item_id: int, record: dict) -> None:
    """Persist a conditional candidate while the previous native archive stays readable."""
    metadata = _item_metadata(db, conn, item_id)
    archive = _archive(db, conn, item_id, metadata)
    metadata["pending_kept_archive"] = {
        "record": _fields(record),
        "previous": archive.id if archive else None,
        "token": uuid4().hex,
    }
    _set_metadata(db, conn, item_id, metadata)


def open_copy(db, conn, item_id: int, record: dict) -> BinaryIO:
    """Return the verified native archive opened by the selected item."""
    archive = _archive(db, conn, item_id, _item_metadata(db, conn, item_id))
    if archive is None or _archive_fields(db, conn, archive) != _fields(record):
        raise CopyUnavailable
    return _verified_stream(db, archive, record)


def _verified_stream(db, archive, record: dict) -> BinaryIO:
    source = _open_archive(db, archive)
    try:
        _verify_open_blob(source, payload_hash=record["digest"], expected_size=record["size"])
    except (OSError, SyncBlobStoreError) as exc:
        source.close()
        raise CopyUnavailable from exc
    return source


def select_existing_archive(db, item_id: int, output_id: int, expected_created_at: str) -> dict:
    """Keep the verified original output selected by its owner, preserving its retention and file."""
    from .reading_bookmark_exchange import writer_barrier

    with db.transaction() as conn:
        writer_barrier(db, conn)
        item = db._read_content_item(item_id, conn, for_update=True)
        if item.origin != "reading":
            raise KeyError("reading_item_not_found")
        if item.created_at != expected_created_at:
            raise CopyUnavailable
        archive = db.get_output_artifact(output_id, connection=conn, for_update=True)
        details = _metadata(archive.metadata_json)
        if (
            archive.type != "reading_archive"
            or type(details.get("item_id")) is not int
            or details["item_id"] != item.id
        ):
            raise CopyUnavailable
        parent_birth, output_birth = parse_iso_utc(item.created_at), parse_iso_utc(archive.created_at)
        if parent_birth is None or output_birth is None or output_birth < parent_birth:
            raise CopyUnavailable
        birth_witness = details.get("item_created_at")
        if birth_witness is not None and birth_witness != item.created_at:
            raise CopyUnavailable
        urls = [details[k] for k in ("url", "canonical_url") if details.get(k) is not None]
        if any(not isinstance(url, str) or not url or url not in (item.url, item.canonical_url) for url in urls):
            raise CopyUnavailable
        if not urls and not birth_witness and explicit_archive_id(_metadata(item.metadata_json)) != output_id:
            raise CopyUnavailable
        fields = _archive_fields(db, conn, archive)
        if fields is None:
            raise CopyUnavailable
        with _verified_stream(db, archive, fields):
            db.update_content_item(
                item_id,
                metadata=kept_archive_metadata(output_id),
                expected_item=item,
                connection=conn,
            )
        return fields


def kept_archive_metadata(output_id: int) -> dict:
    """Point the normal reader and the sync selector at one explicitly retained output."""
    return {
        "archive_output_id": output_id,
        "kept_archive_output_id": output_id,
        "has_archive_copy": True,
        "archive_requested": True,
        "pending_kept_archive": None,
    }


def check_quota(db, conn, item_id: int, record: dict, *, user_limit: int | None) -> None:
    """Bound incoming archives by the native per-copy cap and the selected user's file budget."""
    from .reading_service import READING_ARCHIVE_MAX_BYTES

    size = record["size"]
    if READING_ARCHIVE_MAX_BYTES and size > READING_ARCHIVE_MAX_BYTES:
        raise CopyQuotaExceeded
    metadata = _item_metadata(db, conn, item_id)
    archive = _archive(db, conn, item_id, metadata)
    if _pending(metadata, archive) is None:
        if _archive_fields(db, conn, archive) != _fields(record):
            raise CopyUnavailable
        try:
            with open_copy(db, conn, item_id, record):
                return
        except CopyUnavailable:
            # Native bytes went missing or failed their digest. Reuse this head for a verified repair.
            expect_copy(db, conn, item_id, record)
    if user_limit is None:
        return
    # Previous archive outputs remain independently readable and retain their storage charge.
    outputs = db.backend.execute(
        "SELECT storage_path FROM outputs WHERE user_id=? AND type='reading_archive' AND deleted=0",
        (db.user_id,),
        connection=conn,
    ).rows
    used = 0
    with _output_directory(db) as directory:
        for output in outputs:
            try:
                name = db.resolve_output_storage_path(output["storage_path"])
                with _open_target_at(directory, name) as stored:
                    used += os.fstat(stored.fileno()).st_size
            except FileNotFoundError:
                continue
            except (OSError, ValueError, StoragePathValidationError) as exc:
                raise CopyQuotaExceeded from exc
    if used + size > user_limit:
        raise CopyQuotaExceeded


def install_verified_copy(db, conn, item_id: int, record: dict, source: BinaryIO) -> None:
    """Install verified bytes and publish their native pointer in one owner transaction."""
    metadata = _item_metadata(db, conn, item_id)
    archive = _archive(db, conn, item_id, metadata)
    pending = _pending(metadata, archive)
    if pending is None:
        with open_copy(db, conn, item_id, record):
            return
    if pending["record"] != _fields(record):
        raise CopyUnavailable
    token = UUID(hex=pending["token"]).hex
    # A retry after a crash reuses this verified file. Each native archive owns its own inode.
    name = f"reading_kept_{token}.bin"
    with _output_directory(db) as directory, _temporary_file_at(directory, prefix=".reading-") as (temporary, handle):
        source.seek(0)
        shutil.copyfileobj(source, handle, length=STREAM_CHUNK_SIZE)
        handle.flush()
        os.fsync(handle.fileno())
        try:
            _publish_native_file_at(
                handle,
                directory=directory,
                temporary=temporary,
                name=name,
                expected_size=record["size"],
                payload_hash=record["digest"],
            )
        except (OSError, SyncBlobStoreError) as exc:
            raise CopyUnavailable from exc
    item = db.get_content_item(item_id, connection=conn)
    row = db.create_output_artifact(
        type_="reading_archive",
        title=f"Kept reading copy {token}",
        format_="bin",
        storage_path=name,
        metadata_json=json.dumps(
            {
                "item_id": item_id,
                "item_created_at": item.created_at,
                "url": item.url,
                "canonical_url": item.canonical_url,
                "archive_identity": _fields(record),
            }
        ),
        connection=conn,
    )
    metadata.update(kept_archive_metadata(row.id))
    _set_metadata(db, conn, item_id, metadata)
