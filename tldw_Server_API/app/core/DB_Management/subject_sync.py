"""Erase one data subject's Sync v2 rows and unlink their devices (ADR-373).

Sync's core tables carry no owner. Rows belong to a subject through the datasets
the subject owns, so every ``sync_*`` table with a ``dataset_id`` is found from
the live schema. A Sync table added later is then erased without a change here.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any, Protocol

from tldw_Server_API.app.core.Sync_Contracts.reading_bookmarks import READING_ONLY_DATASET

from . import content_backend
from .backends.base import BackendType
from .notes_deletion_home import _bindings
from .scope_context import get_scope, scoped_context
from .sqlite_policy import configure_sqlite_connection
from .Sync_DB import SyncDatabase, utcnow_iso

_OWNED = "dataset_id IN (SELECT dataset_id FROM sync_datasets WHERE owner_user_id=?)"
# The permanent, content-free note-deletion records of ADR-313.
_KEPT = frozenset(
    (
        "sync_notes_deletion_home",
        "sync_notes_deletion_barriers",
        "sync_notes_purge_retired_envelopes",
        "sync_notes_purge_product_proofs",
        "sync_notes_purge_progress",
        "sync_notes_purge_ack",
        "sync_notes_purge_attachment_ids",
        "sync_notes_purge_blob_receipts",
        "sync_notes_purge_blob_uploads",
    )
)
# Rows that name the subject directly, possibly under a dataset the subject does not own.
_BY_USER = (
    "sync_device_authorizations",
    "sync_key_records",
    "sync_personal_context_link_receipts",
    "sync_personal_context_activations",
)
_OTHER_STORE_LOCK_SECONDS = 10


class NoteFilesNotCovered(RuntimeError):
    """The erasure would destroy the only copy of files on notes it keeps."""


class SubjectFiles(Protocol):
    """The attachment storage operations an erasure needs."""

    def delete_namespace(self, storage_namespace_id: str) -> None: ...

    def delete_upload(self, upload_id: str) -> None: ...

    def delete_shared_blobs(self, storage_keys: set[str], used: Callable[[set[str]], set[str]]) -> None: ...


def count_sync_history(db: SyncDatabase, owner: str) -> int:
    """Count the subject's synced changes."""
    return int(db.execute(f"SELECT COUNT(*) AS n FROM sync_envelopes WHERE {_OWNED}", (owner,)).rows[0]["n"])  # nosec B608


def has_note_files(db: SyncDatabase, owner: str, connection: Any = None) -> bool:
    """Whether Sync holds the only copy of files attached to the subject's notes (ADR-038).

    Current clients bind files to revisions. Older ones store them inline or through
    an upload session without a binding.
    """
    of_notes = "domain IN ('notes.note','attachment.ref')"
    return any(
        db.execute(f"{sql} LIMIT 1", (owner,), connection=connection).rows
        for sql in (
            "SELECT 1 FROM sync_attachment_revision_bindings b JOIN sync_blob_objects o ON o.blob_id=b.resolved_blob_id "
            f"WHERE b.retention_released_at IS NULL AND o.status<>'deleted' AND b.{_OWNED}",  # nosec B608
            f"SELECT 1 FROM sync_attachments WHERE {of_notes} AND {_OWNED}",  # nosec B608
            "SELECT 1 FROM sync_blob_upload_sessions b JOIN sync_blob_objects o ON o.blob_id=b.blob_id "
            f"WHERE b.{of_notes} AND o.status<>'deleted' AND b.{_OWNED} AND NOT EXISTS (SELECT 1 "  # nosec B608
            "FROM sync_attachment_revision_bindings r WHERE r.dataset_id=b.dataset_id AND r.attachment_id=b.attachment_id "
            "AND r.blob_hash=b.payload_hash)",
        )
    )


def _dataset_tables(db: SyncDatabase, conn: Any) -> list[str]:
    if db.backend_type == BackendType.POSTGRESQL:
        query = (
            "SELECT c.table_name AS name FROM information_schema.columns c JOIN information_schema.tables t "
            "ON t.table_schema=c.table_schema AND t.table_name=c.table_name AND t.table_type='BASE TABLE' "
            "WHERE c.table_schema=current_schema() AND c.column_name='dataset_id'"
        )
    else:
        query = (
            "SELECT m.name AS name FROM sqlite_master m JOIN pragma_table_info(m.name) c "
            "WHERE m.type='table' AND c.name='dataset_id'"
        )
    names = {row["name"] for row in db.execute(query, connection=conn).rows}
    tables = {name for name in names if name.startswith("sync_")} - _KEPT - {"sync_datasets"}
    # Ingress receipts reference envelopes, so envelopes go last.
    return sorted(tables, key=lambda name: (name == "sync_envelopes", name))


def _used_in(execute: Callable[[str, tuple[Any, ...]], list[Any]], keys: set[str], owned: str, params: tuple[Any, ...]) -> set[str]:
    sql = f"SELECT 1 FROM sync_blob_objects WHERE storage_key=?{owned} LIMIT 1"  # nosec B608
    return {key for key in keys if execute(sql, (key, *params))}


def _used_by_other_stores(paths: list[Path], stores: list[SyncDatabase], keys: set[str]) -> set[str]:
    """Find files another store points to. Taking its write lock waits for an upload already in progress."""
    used: set[str] = set()
    for db in stores:
        with db.backend.transaction() as conn:
            if db.backend_type == BackendType.POSTGRESQL:
                db.execute("LOCK TABLE sync_blob_objects IN SHARE MODE", connection=conn)
            used |= _used_in(lambda sql, params: db.execute(sql, params, connection=conn).rows, keys, "", ())  # noqa: B023 -- called before the loop moves on
    for path in paths:
        if keys <= used:
            break
        uri = f"{path.resolve().as_uri()}?mode=rw"
        with closing(sqlite3.connect(uri, uri=True, timeout=_OTHER_STORE_LOCK_SECONDS, isolation_level=None)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='sync_blob_objects'").fetchone():
                used |= _used_in(lambda sql, params: conn.execute(sql, params).fetchall(), keys - used, "", ())  # noqa: B023 -- called before the loop moves on
            conn.execute("ROLLBACK")
    return used


def erase_sync_store(
    db: SyncDatabase,
    owner: str,
    files: SubjectFiles,
    other_paths: list[Path],
    other_stores: list[SyncDatabase],
    *,
    erase_note_files: bool,
) -> int:
    """Unlink the subject's devices and delete their datasets, rows and files in one transaction.

    An interruption rolls the rows back, so the next run finds the files again.
    ``other_paths`` and ``other_stores`` may point to files this store shares.
    """
    postgres = db.backend_type == BackendType.POSTGRESQL
    # Row-level security may hide the ledger enrollment from an unscoped session.
    with scoped_context(user_id=owner, session_role=getattr(get_scope(), "session_role", None)):
        with db.backend.transaction() as conn:

            def rows(sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
                return db.execute(sql, params, connection=conn).rows

            if postgres:
                # A write reads its dataset first, or for an upload chunk locks only its session.
                # This waits for writes in progress and makes later ones find those rows gone.
                # Locking the whole session table would deadlock with an upload being cancelled.
                rows("LOCK TABLE sync_datasets IN ACCESS EXCLUSIVE MODE")
                rows(f"SELECT 1 FROM sync_blob_upload_sessions WHERE {_OWNED} FOR UPDATE", (owner,))  # nosec B608
            else:
                rows("PRAGMA secure_delete=ON")
            if not erase_note_files and has_note_files(db, owner, conn):
                raise NoteFilesNotCovered
            erased = rows(f"SELECT COUNT(*) AS n FROM sync_envelopes WHERE {_OWNED}", (owner,))[0]["n"]  # nosec B608
            namespaces = rows(
                f"SELECT storage_namespace_id AS id FROM sync_dataset_storage_namespaces WHERE {_OWNED}", (owner,)  # nosec B608
            )
            for row in namespaces:
                files.delete_namespace(row["id"])
            for row in rows(f"SELECT upload_id AS id FROM sync_blob_upload_sessions WHERE {_OWNED}", (owner,)):  # nosec B608
                files.delete_upload(row["id"])
            prefixes = tuple(f"blobs/v2/{row['id']}/" for row in namespaces)
            shared = {
                row["storage_key"]
                for row in rows(f"SELECT storage_key FROM sync_blob_objects WHERE {_OWNED}", (owner,))  # nosec B608
                if not row["storage_key"].startswith(prefixes)
            }
            files.delete_shared_blobs(
                shared,
                lambda keys: _used_in(rows, keys, f" AND NOT {_OWNED}", (owner,)) | _used_by_other_stores(other_paths, other_stores, keys),
            )

            db.execute(
                "DELETE FROM sync_personal_context_activation_acks WHERE activation_id IN "
                f"(SELECT activation_id FROM sync_personal_context_activations WHERE user_id=? OR {_OWNED})",  # nosec B608
                (owner, owner),
                connection=conn,
            )
            for table in _dataset_tables(db, conn):
                db.execute(f"DELETE FROM {table} WHERE {_OWNED}", (owner,), connection=conn)  # nosec B608
            for table in _BY_USER:
                db.execute(f"DELETE FROM {table} WHERE user_id=?", (owner,), connection=conn)  # nosec B608

            defaults = {
                row["dataset_id"]: bool(row["default_personal"])
                for row in rows("SELECT dataset_id,default_personal FROM sync_notes_deletion_home WHERE owner_id=?", (owner,))
            }
            for dataset_id, binding in _bindings(owner).items():
                defaults.setdefault(dataset_id, binding.get("default_personal") is not False)
            now = utcnow_iso()
            for dataset_id, default in defaults.items():
                metadata = {"default_personal": True, "client_family": "chatbook", READING_ONLY_DATASET: True} if default else {}
                db.execute(
                    "UPDATE sync_datasets SET domain_set_json='[]',metadata_json=?,updated_at=? "
                    "WHERE dataset_id=? AND owner_user_id=?",
                    (json.dumps(metadata), now, dataset_id, owner),
                    connection=conn,
                )
            kept = f" AND dataset_id NOT IN ({','.join('?' * len(defaults))})" if defaults else ""
            db.execute(f"DELETE FROM sync_datasets WHERE owner_user_id=?{kept}", (owner, *defaults), connection=conn)  # nosec B608
            db.execute(
                "UPDATE sync_devices SET status='revoked',revoked_at=COALESCE(revoked_at,?),revoked_reason='data_erasure',"
                "display_name='Unlinked device',user_label=NULL,client_version=NULL,capabilities_json='{}' WHERE user_id=?",
                (now, owner),
                connection=conn,
            )
    if not postgres:
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return int(erased)


def erase_sync_state_in_notes(user_id: int, chacha_path: Path) -> None:
    """Delete what Sync keeps in the content store: unsent changes and note attachment records.

    Only Sync writes attachment records. They describe files that are now gone, and
    would stop the notes they belong to from being deleted.
    """
    from tldw_Server_API.app.core.config import load_comprehensive_config

    owner = str(user_id)
    config = load_comprehensive_config()
    if content_backend.load_content_db_settings(config).backend_type == BackendType.POSTGRESQL:
        backend = content_backend.get_content_backend(config)
        if backend is None:
            raise RuntimeError("PostgreSQL content store unavailable")
        with (
            scoped_context(user_id=user_id, session_role=getattr(get_scope(), "session_role", None)),
            backend.transaction() as conn,
        ):
            for table, column in (("sync_outbox", "owner_id"), ("note_attachments", "client_id")):
                if backend.table_exists(table, connection=conn):
                    backend.execute(f"DELETE FROM {table} WHERE {column}=?", (owner,), connection=conn)  # nosec B608
        return
    if not chacha_path.is_file():
        return
    with closing(sqlite3.connect(f"{chacha_path.resolve().as_uri()}?mode=rw", uri=True)) as conn, conn:
        configure_sqlite_connection(conn, use_wal=False, synchronous=None)
        conn.execute("PRAGMA secure_delete=ON")
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "sync_outbox" in tables:
            conn.execute("DELETE FROM sync_outbox WHERE owner_id=?", (owner,))
        if "note_attachments" in tables:
            # The file belongs to one user, whichever writer label a row carries.
            conn.execute("DELETE FROM note_attachments")
