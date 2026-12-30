"""Install manual manuscript snapshots during versioned ChaCha initialization."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

_SCHEMA = "manuscript_versions"
_VERSION = 1
_READ_VERSION = "SELECT version FROM db_schema_version WHERE schema_name = "


def _installed(row: Any) -> bool:
    """Accept v1 and leave databases written by newer code untouched."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError

    if row is None:
        return False
    if row["version"] != _VERSION:
        raise SchemaError(f"Unsupported {_SCHEMA} storage version {row['version']}.")
    return True


def install_manuscript_versions(execute: Callable[[str], Any], *, postgres: bool) -> None:
    """Create missing storage and retain the historical key, foreign key and indexes."""
    timestamp = "TIMESTAMPTZ" if postgres else "TIMESTAMP"
    execute(f"""CREATE TABLE IF NOT EXISTS manuscript_versions (
        id TEXT PRIMARY KEY,
        entity_type TEXT NOT NULL CHECK(entity_type IN ('manuscript','chapter','scene')),
        entity_id TEXT NOT NULL,
        project_id TEXT NOT NULL REFERENCES manuscript_projects(id) ON DELETE CASCADE,
        version_number INTEGER NOT NULL,
        label TEXT,
        payload_json TEXT NOT NULL,
        created_at {timestamp} NOT NULL,
        client_id TEXT NOT NULL DEFAULT 'unknown',
        UNIQUE(entity_type, entity_id, version_number)
    )""")
    execute(
        "CREATE INDEX IF NOT EXISTS idx_manuscript_versions_entity "
        "ON manuscript_versions(entity_type, entity_id, version_number DESC)"
    )
    execute(
        "CREATE INDEX IF NOT EXISTS idx_manuscript_versions_project ON manuscript_versions(project_id, created_at DESC)"
    )


def ensure_manuscript_version_schema(db: CharactersRAGDB) -> None:
    """Recheck under the backend schema lock and commit storage and version together."""
    if db.backend_type == BackendType.SQLITE:
        query = _READ_VERSION + "?"
        if _installed(db.get_connection().execute(query, (_SCHEMA,)).fetchone()):
            return
        with db.transaction() as conn:
            if not _installed(conn.execute(query, (_SCHEMA,)).fetchone()):
                install_manuscript_versions(conn.execute, postgres=False)
                conn.execute("INSERT INTO db_schema_version(schema_name,version) VALUES (?,?)", (_SCHEMA, _VERSION))
        return

    from tldw_Server_API.app.core.DB_Management.chacha.schema_bootstrap import (
        _POSTGRES_SCHEMA_BOOTSTRAP_LOCK_TIMEOUT,
        postgres_schema_migration,
    )

    backend = db.backend
    query = _READ_VERSION + "%s"
    with backend.transaction() as conn:
        if _installed(backend.execute(query, (_SCHEMA,), connection=conn).first):
            return
    with postgres_schema_migration(backend, _POSTGRES_SCHEMA_BOOTSTRAP_LOCK_TIMEOUT) as conn:
        if _installed(backend.execute(query, (_SCHEMA,), connection=conn).first):
            return
        # The previous PostgreSQL writer supplied UTC strings to a zone-less TIMESTAMP.
        # Preserve their instants even if the migration session uses another time zone.
        old_type = backend.execute(
            """SELECT data_type FROM information_schema.columns WHERE table_schema = current_schema()
               AND table_name = 'manuscript_versions' AND column_name = 'created_at'""",
            connection=conn,
        ).scalar
        if old_type == "timestamp without time zone":
            backend.execute(
                "ALTER TABLE manuscript_versions ALTER COLUMN created_at TYPE TIMESTAMPTZ "
                "USING created_at AT TIME ZONE 'UTC'",
                connection=conn,
            )
        install_manuscript_versions(lambda stmt: backend.execute(stmt, connection=conn), postgres=True)
        backend.execute(
            "INSERT INTO db_schema_version(schema_name,version) VALUES (%s,%s)", (_SCHEMA, _VERSION), connection=conn
        )
