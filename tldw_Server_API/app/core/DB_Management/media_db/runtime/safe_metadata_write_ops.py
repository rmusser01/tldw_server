"""Transaction-local document version metadata and identifier index writes."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from datetime import datetime
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.Utils.metadata_utils import normalize_safe_metadata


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
) -> None:
    """
    Update DocumentVersions.safe_metadata (and bump version/last_modified)
    for a specific version and keep the identifier index in sync.

    This helper encapsulates the repeated SQL + identifier upsert logic used
    by the safe-metadata write endpoints.
    """
    try:
        now_ts = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    except Exception:  # pragma: no cover - extremely unlikely
        now_ts = None

    if now_ts is not None:
        db.execute_query(
            "UPDATE DocumentVersions SET safe_metadata=?, version=version+1, last_modified=? WHERE id=? AND deleted=0",
            (safe_metadata_json, now_ts, dv_id),
            connection=connection,
        )
    else:
        db.execute_query(
            "UPDATE DocumentVersions SET safe_metadata=?, version=version+1 WHERE id=? AND deleted=0",
            (safe_metadata_json, dv_id),
            connection=connection,
        )

    write_version_identifiers(db, dv_id, merged_metadata, connection)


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
        _identifier_value(metadata, "doi", "DOI"),
        _identifier_value(metadata, "pmid", "PMID"),
        _identifier_value(metadata, "pmcid", "PMCID"),
        _identifier_value(metadata, "arxiv_id", "arxiv", "arXiv", "ArXiv"),
        _identifier_value(metadata, "s2_paper_id", "paperId"),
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


def _identifier_value(metadata: Mapping[str, Any], field: str, *aliases: str) -> Any:
    """Match the public lookup format while preserving the submitted version JSON."""
    value = next((metadata[key] for key in (field, *aliases) if key in metadata), None)
    if value is None or isinstance(value, (list, dict)):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        return normalize_safe_metadata({field: value})[field]
    except ValueError:
        # Historical ingestion accepted malformed scalar IDs. Other IDs can still be indexed.
        return value
