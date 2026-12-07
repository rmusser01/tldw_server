"""Transaction-local document version metadata and identifier index writes."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from datetime import datetime
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import (
    AuthorizationDeniedError,
    BackendType,
    ConstraintViolationError,
    TransientContentionError,
)
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.Utils.metadata_utils import normalize_safe_metadata

_KNOWN_NON_MISSING_TABLE_ERRORS = (
    ConstraintViolationError,
    AuthorizationDeniedError,
    TransientContentionError,
)

_SAVEPOINT_SQL: dict[str, tuple[str, str, str]] = {
    "document_version_write": (
        "SAVEPOINT document_version_write",
        "ROLLBACK TO SAVEPOINT document_version_write",
        "RELEASE SAVEPOINT document_version_write",
    ),
    "document_version_identifiers": (
        "SAVEPOINT document_version_identifiers",
        "ROLLBACK TO SAVEPOINT document_version_identifiers",
        "RELEASE SAVEPOINT document_version_identifiers",
    ),
}


@contextmanager
def _named_savepoint(db: Any, connection: Any, name: str) -> Iterator[None]:
    """Run a block inside a named savepoint without masking the primary exception."""
    save_sql, rollback_sql, release_sql = _SAVEPOINT_SQL[name]
    db.execute_query(save_sql, (), connection=connection)
    try:
        yield
    except BaseException:
        try:
            db.execute_query(rollback_sql, (), connection=connection)
            db.execute_query(release_sql, (), connection=connection)
        except Exception as cleanup_exc:
            logger.warning(
                "Savepoint {} rollback/release failed during error cleanup: {}",
                name,
                type(cleanup_exc).__name__,
            )
        raise
    else:
        db.execute_query(release_sql, (), connection=connection)


@contextmanager
def version_write_savepoint(db: Any, connection: Any) -> Iterator[None]:
    """Keep a failed version and identifier write out of the caller's transaction."""
    with _named_savepoint(db, connection, "document_version_write"):
        yield


def _has_known_non_missing_table_cause(exc: BaseException) -> bool:
    """Return True when the exception chain already proves the table is not missing."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, _KNOWN_NON_MISSING_TABLE_ERRORS):
            return True
        current = current.__cause__
    return False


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
        with (
            _named_savepoint(db, connection, "document_version_identifiers")
            if postgres
            else nullcontext()
        ):
            result = db.execute_query(sql, params, connection=connection)
            if result.rowcount != 1:
                raise DatabaseError("Document version identifier write did not affect one row")
    except (sqlite3.OperationalError, DatabaseError) as exc:
        message = str(exc).lower()
        missing_index = "documentversionidentifiers" in message and (
            "no such table" in message or "does not exist" in message or "undefined table" in message
        )
        if postgres and not _has_known_non_missing_table_cause(exc):
            # The native backend redacts driver errors. Verify the relation after the savepoint rollback.
            try:
                probe_row = db.execute_query(
                    "SELECT to_regclass('documentversionidentifiers') IS NULL AS absent",
                    (),
                    connection=connection,
                ).fetchone()
                missing_index = bool(probe_row["absent"]) if probe_row is not None else False
            except Exception as probe_exc:
                logger.warning(
                    "Failed to probe DocumentVersionIdentifiers existence after write error: {}",
                    type(probe_exc).__name__,
                )
                missing_index = False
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
