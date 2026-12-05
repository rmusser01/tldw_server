"""Transaction-local document version metadata and identifier index writes."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.errors import ConflictError, DatabaseError


@contextmanager
def version_write_savepoint(db: Any, connection: Any) -> Iterator[None]:
    """Keep a failed version and identifier write out of the caller's transaction."""
    db.execute_query("SAVEPOINT document_version_write", (), connection=connection)
    try:
        yield
    except BaseException:
        db.execute_query("ROLLBACK TO SAVEPOINT document_version_write", (), connection=connection)
        raise
    finally:
        db.execute_query("RELEASE SAVEPOINT document_version_write", (), connection=connection)


def update_version_safe_metadata_in_transaction(
    db: Any,
    dv_id: int,
    safe_metadata_json: str | None,
    merged_metadata: Mapping[str, Any],
    connection: Any,
    *,
    expected_version: int | None = None,
) -> None:
    """Update one live version and index its metadata on the caller's transaction."""
    now = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    query = """
        UPDATE DocumentVersions SET safe_metadata=?, version=version+1, last_modified=?, client_id=?
        WHERE id=? AND deleted=0 AND EXISTS (
            SELECT 1 FROM Media m WHERE m.id=DocumentVersions.media_id
            AND m.deleted=0 AND m.is_trash=0 AND m.system_operation_id IS NULL
        )
    """
    params = [safe_metadata_json, now, db.client_id, dv_id]
    if expected_version is not None:
        query += " AND version=?"
        params.append(expected_version)
    query += " RETURNING uuid, version"
    with version_write_savepoint(db, connection):
        changed = db.execute_query(query, tuple(params), connection=connection).fetchone()
        if changed is None:
            raise ConflictError(entity="DocumentVersions", identifier=dv_id)
        write_version_identifiers(db, dv_id, merged_metadata, connection)
        db._log_sync_event(
            connection, "DocumentVersions", changed["uuid"], "update", changed["version"],
            {"safe_metadata": safe_metadata_json}, timestamp=now,
        )


def index_replayed_version_metadata(db: Any, uuid: str, serialized: str | None, connection: Any) -> None:
    """Refresh the peer's identifier projection using its local version row ID."""
    version = db._fetchone_with_connection(connection, "SELECT id FROM DocumentVersions WHERE uuid=?", (uuid,))
    try:
        metadata = json.loads(serialized) if serialized else {}
    except (ValueError, RecursionError):
        metadata = {}  # Historical version rows may carry a non-JSON metadata string.
    write_version_identifiers(db, version["id"], metadata if isinstance(metadata, dict) else {}, connection)


def write_version_identifiers(db: Any, dv_id: int, metadata: Mapping[str, Any], connection: Any) -> None:
    """Persist identifiers with the version, tolerating historical stores without this index."""
    backend = db.backend_type() if callable(db.backend_type) else db.backend_type
    postgres = backend == BackendType.POSTGRESQL
    sql = """
        INSERT INTO DocumentVersionIdentifiers (dv_id, doi, pmid, pmcid, arxiv_id, s2_paper_id)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT (dv_id) DO UPDATE SET doi=EXCLUDED.doi, pmid=EXCLUDED.pmid, pmcid=EXCLUDED.pmcid,
            arxiv_id=EXCLUDED.arxiv_id, s2_paper_id=EXCLUDED.s2_paper_id
    """
    params = (
        dv_id,
        metadata.get("doi") or metadata.get("DOI"),
        metadata.get("pmid") or metadata.get("PMID"),
        metadata.get("pmcid") or metadata.get("PMCID"),
        metadata.get("arxiv_id") or metadata.get("arxiv") or metadata.get("arXiv") or metadata.get("ArXiv"),
        metadata.get("s2_paper_id") or metadata.get("paperId"),
    )
    # PostgreSQL needs a savepoint to continue the version write after a missing legacy index.
    try:
        with connection.transaction() if postgres else nullcontext():
            result = db.execute_query(sql, params, connection=connection)
            if result.rowcount != 1:
                raise DatabaseError("Document version identifier write did not affect one row")
    except (sqlite3.OperationalError, DatabaseError) as exc:
        message = str(exc).lower()
        missing_index = "documentversionidentifiers" in message and (
            "no such table" in message or "does not exist" in message or "undefined table" in message
        )
        if postgres:
            # The native backend redacts driver errors. Verify the relation after the savepoint rollback.
            missing_index = db.execute_query(
                "SELECT to_regclass('documentversionidentifiers') IS NULL AS absent", connection=connection
            ).fetchone()["absent"]
        if not missing_index and "unsupported upsert" not in message:
            raise
        logger.debug("Identifier index unavailable on legacy store for document version {}", dv_id)
