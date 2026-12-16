"""Core media schema helpers."""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING, Any, Protocol

from tldw_Server_API.app.core.DB_Management.media_db.errors import (
    DatabaseError,
    SchemaError,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.noncritical import (
    MEDIA_NONCRITICAL_EXCEPTIONS,
)

if TYPE_CHECKING:
    from sqlglot import exp

try:
    from loguru import logger

    logging = logger
except ImportError:  # pragma: no cover - defensive fallback
    import logging as _stdlib_logging

    logger = _stdlib_logging.getLogger("media_db_core_media_schema")
    logging = logger


_MEDIA_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    MEDIA_NONCRITICAL_EXCEPTIONS
)

_EXPECTED_MEDIA_COLUMNS = {
    "id",
    "url",
    "title",
    "type",
    "content",
    "author",
    "ingestion_date",
    "transcription_model",
    "is_trash",
    "trash_date",
    "vector_embedding",
    "chunking_status",
    "vector_processing",
    "content_hash",
    "source_hash",
    "uuid",
    "last_modified",
    "version",
    "org_id",
    "team_id",
    "visibility",
    "owner_user_id",
    "latest_transcription_run_id",
    "next_transcription_run_id",
    "client_id",
    "deleted",
    "prev_version",
    "merge_parent_uuid",
    "system_operation_id",
    "system_operation_kind",
    "system_source_identity",
    "system_content_hash",
}

_POSTGRES_REQUIRED_TABLES = [
    "media",
    "keywords",
    "mediakeywords",
    "operationownedclonekeywords",
    "transcripts",
    "mediachunks",
    "unvectorizedmediachunks",
    "documentversions",
    "documentversionidentifiers",
    "documentstructureindex",
    "sync_log",
    "chunkingtemplates",
    "claims",
    "audio_presets",
]

_SQLITE_ADDITIONAL_CORE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS output_templates (
    id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL,
    name TEXT NOT NULL,
    type TEXT NOT NULL,
    format TEXT NOT NULL,
    body TEXT NOT NULL,
    description TEXT,
    is_default INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_output_templates_user ON output_templates(user_id);
CREATE UNIQUE INDEX IF NOT EXISTS ux_output_templates_user_name ON output_templates(user_id, name);

CREATE TABLE IF NOT EXISTS reading_highlights (
    id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL,
    item_id INTEGER NOT NULL,
    quote TEXT NOT NULL,
    start_offset INTEGER,
    end_offset INTEGER,
    color TEXT,
    note TEXT,
    created_at TEXT NOT NULL,
    anchor_strategy TEXT NOT NULL DEFAULT 'fuzzy_quote',
    content_hash_ref TEXT,
    context_before TEXT,
    context_after TEXT,
    state TEXT NOT NULL DEFAULT 'active'
);
CREATE INDEX IF NOT EXISTS idx_highlights_user_item ON reading_highlights(user_id, item_id);

CREATE TABLE IF NOT EXISTS collection_tags (
    id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL,
    name TEXT NOT NULL,
    UNIQUE (user_id, name)
);

CREATE TABLE IF NOT EXISTS content_items (
    id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL,
    origin TEXT NOT NULL,
    origin_type TEXT,
    origin_id INTEGER,
    url TEXT,
    canonical_url TEXT,
    domain TEXT,
    title TEXT,
    summary TEXT,
    notes TEXT,
    content_hash TEXT,
    word_count INTEGER,
    published_at TEXT,
    status TEXT,
    favorite INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT,
    media_id INTEGER,
    job_id INTEGER,
    run_id INTEGER,
    source_id INTEGER,
    read_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_content_items_user_canonical ON content_items(user_id, canonical_url) WHERE canonical_url IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS ux_content_items_user_hash ON content_items(user_id, content_hash) WHERE content_hash IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_content_items_user_updated ON content_items(user_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_content_items_user_domain ON content_items(user_id, domain);
CREATE INDEX IF NOT EXISTS idx_content_items_job ON content_items(job_id);
CREATE INDEX IF NOT EXISTS idx_content_items_run ON content_items(run_id);

CREATE TABLE IF NOT EXISTS content_item_tags (
    item_id INTEGER NOT NULL,
    tag_id INTEGER NOT NULL,
    UNIQUE (item_id, tag_id)
);

CREATE VIRTUAL TABLE IF NOT EXISTS content_items_fts USING fts5(
    title,
    summary,
    metadata,
    content=''
);
"""


class _SQLiteCursor(Protocol):
    def fetchall(self) -> list[Any]: ...

    def fetchone(self) -> Any: ...


class _SQLiteConnection(Protocol):
    def executescript(self, script: str) -> Any: ...

    def execute(self, query: str) -> _SQLiteCursor: ...


class _PostgresBackend(Protocol):
    def execute(
        self,
        query: str,
        params: tuple[object, ...] | None = None,
        *,
        connection: object,
    ) -> object: ...

    def table_exists(self, table: str, *, connection: object) -> bool: ...

    def get_table_info(self, table: str, *, connection: object) -> list[dict[str, Any]]: ...

    def escape_identifier(self, identifier: str) -> str: ...


class SupportsSqliteCoreMediaSchema(Protocol):
    db_path_str: str
    _TABLES_SQL_V1: str
    _INDICES_SQL_V1: str
    _TRIGGERS_SQL_V1: str
    _SCHEMA_UPDATE_VERSION_SQL_V1: str
    _CLAIMS_TABLE_SQL: str
    _MEDIA_FILES_TABLE_SQL: str
    _TTS_HISTORY_TABLE_SQL: str
    _AUDIO_PRESETS_TABLE_SQL: str
    _DATA_TABLES_SQL: str
    _CURRENT_SCHEMA_VERSION: int

    def _ensure_sqlite_email_schema(self, conn: _SQLiteConnection) -> None: ...

    def _ensure_fts_structures(self, conn: _SQLiteConnection) -> None: ...


class SupportsPostgresCoreMediaSchema(Protocol):
    _TABLES_SQL_V1: str
    _CLAIMS_TABLE_SQL: str
    _MEDIA_FILES_TABLE_SQL: str
    _TTS_HISTORY_TABLE_SQL: str
    _AUDIO_PRESETS_TABLE_SQL: str
    _DATA_TABLES_SQL: str
    _INDICES_SQL_V1: str
    _CURRENT_SCHEMA_VERSION: int
    backend: _PostgresBackend
    _sync_entity_column: str

    def _convert_sqlite_sql_to_postgres_statements(self, sql: str) -> list[str]: ...

    def _ensure_postgres_email_schema(self, conn: Any) -> None: ...


def _build_sqlite_core_schema_script(db: SupportsSqliteCoreMediaSchema) -> str:
    return f"""
        {db._TABLES_SQL_V1}
        {db._INDICES_SQL_V1}
        {db._TRIGGERS_SQL_V1}
        {db._SCHEMA_UPDATE_VERSION_SQL_V1}
        {db._CLAIMS_TABLE_SQL}
        {db._MEDIA_FILES_TABLE_SQL}
        {db._TTS_HISTORY_TABLE_SQL}
        {db._AUDIO_PRESETS_TABLE_SQL}
        {db._DATA_TABLES_SQL}
        {_SQLITE_ADDITIONAL_CORE_SCHEMA_SQL}
    """


def _validate_sqlite_media_table(conn: _SQLiteConnection) -> None:
    cursor = conn.execute("PRAGMA table_info(Media)")
    columns = {row["name"] for row in cursor.fetchall()}
    if not _EXPECTED_MEDIA_COLUMNS.issubset(columns):
        missing_cols = _EXPECTED_MEDIA_COLUMNS - columns
        raise SchemaError(
            f"Validation Error: Media table is missing columns after creation: {missing_cols}"
        )


def _verify_sqlite_schema_version(
    db: SupportsSqliteCoreMediaSchema,
    conn: _SQLiteConnection,
) -> None:
    cursor = conn.execute("SELECT version FROM schema_version LIMIT 1")
    version_row = cursor.fetchone()
    version_in_db = version_row["version"] if version_row else None
    if version_in_db != db._CURRENT_SCHEMA_VERSION:
        logging.error(
            "[Schema V1] Version check failed after schema script. Found: {}",
            version_in_db if version_row else "None",
        )
        raise SchemaError("Schema version update did not take effect after schema script.")


def apply_sqlite_core_media_schema(
    db: SupportsSqliteCoreMediaSchema,
    conn: _SQLiteConnection,
) -> None:
    """Apply the SQLite base schema through the package-owned helper."""

    logging.info("Applying initial schema (Version 1) to DB: {}...", db.db_path_str)
    try:
        full_schema_script = _build_sqlite_core_schema_script(db)

        logging.debug("[Schema V1] Applying full schema script...")
        conn.executescript(full_schema_script)
        logging.debug("[Schema V1] Full schema script executed.")

        db._ensure_sqlite_email_schema(conn)

        try:
            _validate_sqlite_media_table(conn)
            logging.debug("[Schema V1] Media table structure validated successfully.")
        except (sqlite3.Error, SchemaError) as val_err:
            logging.error(
                "[Schema V1] Validation failed after table creation: {}",
                val_err,
                exc_info=True,
            )
            raise

        _verify_sqlite_schema_version(db, conn)
        logging.debug(
            "[Schema V1] Version check confirmed version is {}.",
            db._CURRENT_SCHEMA_VERSION,
        )
        logging.info(
            "[Schema V1] Core Schema V1 (incl. version update) applied successfully for DB: {}.",
            db.db_path_str,
        )

        try:
            logging.debug("[Schema V1] Applying FTS Tables...")
            db._ensure_fts_structures(conn)
            logging.info("[Schema V1] FTS Tables created successfully.")
        except (sqlite3.Error, DatabaseError) as fts_err:
            logging.error(
                "[Schema V1] Failed to create FTS tables: {}", fts_err, exc_info=True
            )

    except SchemaError:
        raise
    except sqlite3.Error as exc:
        logging.error(
            "[Schema V1] Application failed during schema script: {}",
            exc,
            exc_info=True,
        )
        raise DatabaseError(f"DB schema V1 setup failed: {exc}") from exc
    except _MEDIA_NONCRITICAL_EXCEPTIONS as exc:
        logging.error(
            "[Schema V1] Unexpected error during schema V1 application: {}",
            exc,
            exc_info=True,
        )
        raise DatabaseError(f"Unexpected error applying schema V1: {exc}") from exc


def ensure_postgres_sync_log_contract(
    db: SupportsPostgresCoreMediaSchema, conn: Any, *, validate_only: bool = False
) -> None:
    """Preserve either application-owned sync identity while ensuring Media's contract.

    ChaCha may create this shared table first. Normalize only its known older
    shape, in the caller's schema transaction, without renaming stored identities.
    """
    backend = db.backend
    columns = {column["name"]: column for column in backend.get_table_info("sync_log", connection=conn)}
    identifiers = columns.keys() & {"entity_id", "entity_uuid"}
    if len(identifiers) != 1:
        raise SchemaError("Unsupported sync_log identifier columns")
    identifier = next(iter(identifiers))
    for name in (identifier, "operation", "payload"):
        if name not in columns or columns[name]["type"] != "text":
            raise SchemaError("Unsupported sync_log column types")
    if columns[identifier]["nullable"] or columns["operation"]["nullable"]:
        raise SchemaError("Unsupported sync_log required columns")
    for name in ("org_id", "team_id"):
        if name in columns and (columns[name]["type"] not in {"integer", "bigint"} or not columns[name]["nullable"]):
            raise SchemaError("Unsupported sync_log scope columns")

    checks = backend.execute(
        """SELECT c.conname, pg_get_constraintdef(c.oid) AS definition,
                  c.conkey = ARRAY[a.attnum] AS only_operation
           FROM pg_constraint c
           JOIN pg_attribute a ON a.attrelid=c.conrelid AND a.attname='operation'
           WHERE c.conrelid='sync_log'::regclass AND c.contype='c'
             AND a.attnum=ANY(c.conkey)""",
        connection=conn,
    ).rows
    known_old = "CHECK ((operation = ANY (ARRAY['create'::text, 'update'::text, 'delete'::text])))"
    known_current = "CHECK ((operation = ANY (ARRAY['create'::text, 'update'::text, 'delete'::text, 'link'::text, 'unlink'::text])))"
    if len(checks) != 1 or not checks[0]["only_operation"]:
        raise SchemaError("Unsupported sync_log operation constraints")
    # Compare PostgreSQL's canonical output exactly; whitespace inside literals is data.
    definition = checks[0]["definition"]
    if definition not in {known_old, known_current}:
        raise SchemaError("Unsupported sync_log operation constraint")

    if validate_only and (
        any(name not in columns for name in ("org_id", "team_id"))
        or definition != known_current or not columns["payload"]["nullable"]
    ):
        raise SchemaError("PostgreSQL sync_log requires schema-owner migration")

    for name in ("org_id", "team_id"):
        if name not in columns:
            backend.execute(
                f"ALTER TABLE sync_log ADD COLUMN {backend.escape_identifier(name)} BIGINT",
                connection=conn,
            )
    if definition == known_old:
        constraint = backend.escape_identifier(checks[0]["conname"])
        backend.execute(f"ALTER TABLE sync_log DROP CONSTRAINT {constraint}", connection=conn)
        backend.execute(
            f"ALTER TABLE sync_log ADD CONSTRAINT {constraint} "
            "CHECK (operation IN ('create','update','delete','link','unlink'))",
            connection=conn,
        )
    if not columns["payload"]["nullable"]:
        backend.execute("ALTER TABLE sync_log ALTER COLUMN payload DROP NOT NULL", connection=conn)
    db._sync_entity_column = identifier


_KEYWORD_IDENTITY_INDEX = "idx_keywords_keyword_identity"
# Lookup indexes for KeywordsRepository.match_identities: every row by LOWER(keyword)
# (restoring a soft-deleted keyword needs deleted rows too) and the non-ASCII rows its
# identity fallback reads.
_KEYWORD_LOOKUP_INDEXES = {
    "idx_keywords_lower_keyword": "ON keywords (LOWER(keyword))",
    "idx_keywords_non_ascii": "ON keywords (id) WHERE keyword ~ '[^[:ascii:]]'",
}


def ensure_postgres_keyword_identity(db: Any, conn: Any, *, validate_only: bool = False) -> None:
    """Give Postgres Media keywords SQLite's case-insensitive uniqueness (TASK-13950.5).

    The Postgres conversion strips ``keyword UNIQUE COLLATE NOCASE`` to an exact-case
    unique, so Postgres gets a unique ``LOWER(keyword)`` index over active rows. Case
    variants that already coexist are merged first, as ChaCha's ``merge_keywords``
    does: the earliest active row survives with its casing, the others' MediaKeywords
    links move to it without duplicates, and they are soft-deleted (version + 1,
    ``merge_parent_uuid`` = survivor uuid). Like every schema migration, this writes
    no sync_log rows (sync_log is FORCE RLS-scoped per user). The indexes gate it, so it
    runs once; the table lock serializes concurrent bootstraps. Bootstrap calls it after
    the RLS policy ensures, so it takes the keywords lock last.
    """
    backend = db.backend
    names = (_KEYWORD_IDENTITY_INDEX, *_KEYWORD_LOOKUP_INDEXES)
    existing = backend.execute(
        "SELECT indexname FROM pg_indexes WHERE schemaname = current_schema() AND indexname IN (%s, %s, %s)",
        names,
        connection=conn,
    )
    if len(existing.rows) == len(names):
        return
    if validate_only:
        raise SchemaError("PostgreSQL keyword indexes require schema-owner reconciliation")
    backend.execute("LOCK TABLE keywords IN SHARE ROW EXCLUSIVE MODE", connection=conn)
    merges = backend.execute(
        "SELECT id, survivor_id, survivor_uuid FROM ("
        " SELECT id, FIRST_VALUE(id) OVER w AS survivor_id, FIRST_VALUE(uuid) OVER w AS survivor_uuid"
        " FROM keywords WHERE deleted = FALSE"
        " WINDOW w AS (PARTITION BY LOWER(keyword) ORDER BY id)"
        ") ranked WHERE id <> survivor_id ORDER BY id",
        connection=conn,
    ).rows
    for merge in merges:
        backend.execute(
            "INSERT INTO mediakeywords (media_id, keyword_id) "
            "SELECT media_id, %s FROM mediakeywords WHERE keyword_id = %s ON CONFLICT DO NOTHING",
            (merge["survivor_id"], merge["id"]),
            connection=conn,
        )
        backend.execute("DELETE FROM mediakeywords WHERE keyword_id = %s", (merge["id"],), connection=conn)
        backend.execute(
            "UPDATE keywords SET deleted = TRUE, version = version + 1, last_modified = CURRENT_TIMESTAMP, "
            "merge_parent_uuid = %s, keyword_fts_tsv = NULL WHERE id = %s",
            (merge["survivor_uuid"], merge["id"]),
            connection=conn,
        )
    if merges:
        logger.info("Merged {} case-variant Media keyword rows into their earliest variant", len(merges))
    backend.execute(
        f"CREATE UNIQUE INDEX IF NOT EXISTS {_KEYWORD_IDENTITY_INDEX} ON keywords (LOWER(keyword)) WHERE deleted = FALSE",
        connection=conn,
    )
    for name, definition in _KEYWORD_LOOKUP_INDEXES.items():
        backend.execute(f"CREATE INDEX IF NOT EXISTS {name} {definition}", connection=conn)
_POSTGRES_MEDIA_IDENTITY_INDEXES = {
    "ux_media_owner_url": "CREATE UNIQUE INDEX ux_media_owner_url ON public.media USING btree "
    "(COALESCE(owner_user_id::text,client_id,''::text),url)",
    "ux_media_clone_url": "CREATE UNIQUE INDEX ux_media_clone_url ON public.media USING btree "
    "(url) WHERE url LIKE 'tldw-clone://workspace/%'::text",
}


def canonical_postgres_index(definition: str) -> exp.Expression:
    """Compare index definitions without incidental PostgreSQL parentheses."""
    from sqlglot import exp, parse_one

    def undecorate(node: exp.Expression) -> exp.Expression:
        if isinstance(node, exp.Paren):
            return node.this.transform(undecorate, copy=False)
        return node

    return parse_one(definition, read="postgres").transform(undecorate)


def ensure_postgres_media_owner_identity(db: Any, conn: Any, *, validate_only: bool = False) -> None:
    """Migrate source identity atomically, or verify it without runtime DDL."""
    from sqlglot import exp
    from sqlglot.errors import ParseError

    backend = db.backend
    if not validate_only:
        backend.execute("LOCK TABLE public.media IN SHARE ROW EXCLUSIVE MODE", connection=conn)
        for definition in _POSTGRES_MEDIA_IDENTITY_INDEXES.values():
            backend.execute(
                definition.replace("CREATE UNIQUE INDEX ", "CREATE UNIQUE INDEX IF NOT EXISTS ", 1), connection=conn
            )
        # Dependency failures abort the owner's transaction; never cascade into user data.
        backend.execute("ALTER TABLE public.media DROP CONSTRAINT IF EXISTS media_url_key", connection=conn)
    rows = backend.execute(
        """
        SELECT relation.relname AS name,indexes.indisunique,
               indexes.indisvalid AND indexes.indisready AND indexes.indimmediate AS ready,
               pg_get_indexdef(indexes.indexrelid) AS definition
        FROM pg_index AS indexes JOIN pg_class AS relation ON relation.oid=indexes.indexrelid
        WHERE indexes.indrelid='public.media'::regclass
    """,
        connection=conn,
    ).rows
    by_name = {row["name"]: row for row in rows}

    for row in rows:
        if row["indisunique"] is not True or row["name"] in _POSTGRES_MEDIA_IDENTITY_INDEXES:
            continue
        try:
            keys = canonical_postgres_index(row["definition"]).this.args["params"].args["columns"]
            restricts_url = any(column.name.lower() == "url" for key in keys for column in key.find_all(exp.Column))
        except (ParseError, AttributeError, KeyError, TypeError, ValueError) as error:
            raise SchemaError("PostgreSQL source uniqueness requires schema-owner inspection") from error
        if restricts_url:
            raise SchemaError("PostgreSQL source URL identity requires schema-owner migration")

    for name, definition in _POSTGRES_MEDIA_IDENTITY_INDEXES.items():
        row = by_name.get(name)
        try:
            valid = (
                row is not None
                and row["ready"] is True
                and row["indisunique"] is True
                and canonical_postgres_index(row["definition"]) == canonical_postgres_index(definition)
            )
        except (ParseError, TypeError, ValueError):
            valid = False
        if not valid:
            raise SchemaError("PostgreSQL source identity indexes require schema-owner migration")


def apply_postgres_core_media_schema(
    db: SupportsPostgresCoreMediaSchema,
    conn: Any,
) -> None:
    """Apply the PostgreSQL base schema through the package-owned helper."""

    table_statements = db._convert_sqlite_sql_to_postgres_statements(db._TABLES_SQL_V1)
    table_statements += db._convert_sqlite_sql_to_postgres_statements(db._CLAIMS_TABLE_SQL)
    table_statements += db._convert_sqlite_sql_to_postgres_statements(db._MEDIA_FILES_TABLE_SQL)
    table_statements += db._convert_sqlite_sql_to_postgres_statements(db._TTS_HISTORY_TABLE_SQL)
    table_statements += db._convert_sqlite_sql_to_postgres_statements(db._AUDIO_PRESETS_TABLE_SQL)
    table_statements += db._convert_sqlite_sql_to_postgres_statements(db._DATA_TABLES_SQL)

    create_tables = [
        statement
        for statement in table_statements
        if statement.strip().upper().startswith("CREATE TABLE")
    ]
    other_table_statements = [
        statement for statement in table_statements if statement not in create_tables
    ]

    for statement in create_tables:
        logger.debug(f"Applying Postgres base table DDL: {statement[:120]}...")
        db.backend.execute(statement, connection=conn)

    for statement in other_table_statements:
        logger.debug(f"Applying Postgres base initializer DDL: {statement[:120]}...")
        db.backend.execute(statement, connection=conn)

    for table in _POSTGRES_REQUIRED_TABLES:
        if not db.backend.table_exists(table, connection=conn):
            raise SchemaError(f"Postgres schema init missing table: {table}")

    ensure_postgres_sync_log_contract(db, conn)
    index_statements = db._convert_sqlite_sql_to_postgres_statements(db._INDICES_SQL_V1)
    for statement in index_statements:
        if statement.strip().rstrip(";") == "CREATE INDEX IF NOT EXISTS idx_sync_log_entity_uuid ON sync_log(entity_uuid)":
            statement = (
                "CREATE INDEX IF NOT EXISTS idx_sync_log_entity_uuid ON sync_log(entity_id)"
                if db._sync_entity_column == "entity_id" else statement
            )
        logger.debug(f"Applying Postgres index DDL: {statement[:120]}...")
        db.backend.execute(statement, connection=conn)

    db._ensure_postgres_email_schema(conn)
    db.backend.execute(
        "DELETE FROM schema_version WHERE version <> %s",
        (0,),
        connection=conn,
    )
    db.backend.execute(
        "INSERT INTO schema_version (version) VALUES (%s) ON CONFLICT (version) DO NOTHING",
        (0,),
        connection=conn,
    )
    db.backend.execute(
        "UPDATE schema_version SET version = %s",
        (db._CURRENT_SCHEMA_VERSION,),
        connection=conn,
    )
