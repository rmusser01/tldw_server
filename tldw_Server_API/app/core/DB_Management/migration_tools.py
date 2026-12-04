
"""Utilities for migrating SQLite content databases to PostgreSQL."""

from __future__ import annotations

import argparse
import contextlib
import sqlite3
import sys
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseBackend, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase

_MIGRATION_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
    sqlite3.Error,
)


@dataclass
class TableMeta:
    """Metadata describing a table within the source SQLite database."""

    name: str
    source_name: str
    columns: list[str]
    pg_columns: list[str]
    pk_columns: list[str]
    sequence_columns: list[str]
    dependencies: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.name = self.name.lower()
        self.dependencies = {dep.lower() for dep in self.dependencies}
        self.pg_columns = [col.lower() for col in self.pg_columns]
        self.pk_columns = [col.lower() for col in self.pk_columns]
        self.sequence_columns = [col.lower() for col in self.sequence_columns]


_DEFAULT_SKIP_SUFFIXES = (
    '_fts',
    '_fts_data',
    '_fts_idx',
    '_fts_docsize',
    '_fts_config',
)


def _sqlite_quote_identifier(identifier: str) -> str:
    escaped = str(identifier).replace('"', '""')
    return f'"{escaped}"'


def _escape_backend_identifier(backend: DatabaseBackend, identifier: str) -> str:
    escape = getattr(backend, "escape_identifier", None)
    if callable(escape):
        return escape(identifier)
    escaped = str(identifier).replace('"', '""')
    return f'"{escaped}"'


def migrate_sqlite_to_postgres(
    sqlite_path: Path | str,
    postgres_config: DatabaseConfig,
    *,
    batch_size: int = 500,
    skip_tables: Iterable[str] | None = None,
    label: str = 'content',
    user_id: str | None = None,
) -> None:
    """Copy rows from a SQLite database into a PostgreSQL database.

    When user_id is provided, truncation and copy are scoped to that user_id
    for tables that include a user_id column.
    """

    sqlite_path = Path(sqlite_path)
    if not sqlite_path.exists():
        raise FileNotFoundError(f'SQLite database not found: {sqlite_path}')

    logger.info("Starting SQLite to PostgreSQL migration")
    sqlite_conn = sqlite3.connect(str(sqlite_path))
    sqlite_conn.row_factory = sqlite3.Row
    try:
        tables = _introspect_sqlite_schema(sqlite_conn, skip_tables)
        if not tables:
            logger.warning("No tables discovered for SQLite to PostgreSQL migration; skipping")
            return

        insertion_order = _topological_sort(tables)
        logger.debug(
            "Computed insertion order for SQLite to PostgreSQL migration ({} tables)",
            len(insertion_order),
        )

        backend = DatabaseBackendFactory.create_backend(postgres_config)
        try:
            with backend.transaction() as pg_conn:
                _truncate_tables(backend, pg_conn, insertion_order, tables, user_id=user_id)
                for table_name in insertion_order:
                    meta = tables[table_name]
                    _copy_table(sqlite_conn, backend, pg_conn, meta, batch_size, user_id=user_id)
                _sync_sequences(backend, pg_conn, tables)
        finally:
            try:
                backend.get_pool().close_all()
            except _MIGRATION_NONCRITICAL_EXCEPTIONS:  # pragma: no cover - defensive close
                pass
    finally:
        sqlite_conn.close()
    logger.info("Completed SQLite to PostgreSQL migration")


# Insertion order follows the foreign keys. Nullable/defaulted child columns may
# be absent in older databases and are copied when the source provides them.
_WORKFLOW_REQUIRED_COLUMNS = {
    "workflows": (
        "id", "tenant_id", "name", "version", "owner_id", "visibility", "description",
        "tags", "definition_json", "created_at", "updated_at", "is_active",
    ),
    "workflow_runs": ("run_id", "tenant_id", "status", "user_id", "inputs_json", "created_at"),
    "workflow_step_runs": ("step_run_id", "tenant_id", "run_id", "step_id"),
    "workflow_events": ("event_id", "tenant_id", "run_id", "event_seq", "event_type", "created_at"),
    "workflow_artifacts": ("artifact_id", "tenant_id", "run_id", "created_at"),
}


# Older workflow databases predate these tables. Missing tables represent
# empty history in a full replacement; schema version belongs to the target.
_WORKFLOW_OPTIONAL_TABLES = {
    "workflow_step_attempts": (
        "attempt_id", "tenant_id", "run_id", "step_run_id", "step_id", "attempt_number", "status", "started_at",
    ),
    "workflow_research_waits": (
        "wait_id", "tenant_id", "workflow_run_id", "step_id", "research_run_id", "checkpoint_id", "checkpoint_type",
        "wait_status", "wait_payload_json", "created_at", "updated_at",
    ),
    "workflow_webhook_dlq": ("id", "tenant_id", "run_id", "url", "created_at"),
    "workflow_event_counters": ("run_id", "next_seq"),
}
_WORKFLOW_TABLES = _WORKFLOW_REQUIRED_COLUMNS | _WORKFLOW_OPTIONAL_TABLES


def _workflow_source_tables(source: sqlite3.Connection) -> list[TableMeta]:
    """Validate the imported tables while the source snapshot is held."""
    existing = {
        row[0].lower() for row in source.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    tables = []
    for name, required in _WORKFLOW_TABLES.items():
        if name not in existing:
            if name in _WORKFLOW_OPTIONAL_TABLES:
                continue
            raise ValueError(f"Workflows SQLite source is missing table {name}")
        columns = [row["name"] for row in source.execute("SELECT name FROM pragma_table_info(?)", (name,))]
        source_name = name
        available = {column.lower() for column in columns}
        if name == "workflow_step_runs" and "tenant_id" not in available:
            # Read the v5 tenant backfill from the parent run without upgrading the source file.
            source.execute(
                "CREATE TEMP VIEW workflow_import_legacy_steps AS "
                "SELECT s.*, r.tenant_id AS tenant_id FROM main.workflow_step_runs AS s "
                "LEFT JOIN main.workflow_runs AS r ON r.run_id = s.run_id"
            )
            source_name = "workflow_import_legacy_steps"
            columns.append("tenant_id")
            available.add("tenant_id")
        missing = set(required).difference(available)
        if missing:
            raise ValueError(f"Workflows SQLite table {name} is missing columns: {', '.join(sorted(missing))}")
        # Definition imports have always used this explicit projection.
        if name == "workflows":
            columns = list(required)
        tables.append(TableMeta(
            name=name, source_name=source_name, columns=columns, pg_columns=columns.copy(),
            pk_columns=[required[0]], sequence_columns=[],
        ))
    return tables


def _advance_workflow_sequences(backend: DatabaseBackend, pg_conn: Any) -> None:
    """Keep workflow serials ahead of imported IDs and preserve allocations on rollback."""
    for table, column in (("workflows", "id"), ("workflow_events", "event_id"), ("workflow_webhook_dlq", "id")):
        sequence = backend.execute(
            f"SELECT seqrelid::regclass::text AS name, seqstart, seqincrement, seqcache, "  # nosec B608
            f"(SELECT MAX({column}) FROM {table}) AS imported_max FROM pg_sequence "
            "WHERE seqrelid = pg_get_serial_sequence(%s, %s)::regclass",
            (table, column), connection=pg_conn,
        ).first
        if not sequence or sequence["imported_max"] is None:
            continue
        # regclass renders a quoted SQL identifier. Reapply the recorded start
        # to lock out direct nextval calls before reading the allocation state.
        name = sequence["name"]
        backend.execute(f"ALTER SEQUENCE {name} START WITH {int(sequence['seqstart'])}", connection=pg_conn)
        state = backend.execute(f"SELECT last_value, is_called FROM {name}", connection=pg_conn).one  # nosec B608
        next_id = state["last_value"] + (sequence["seqincrement"] if state["is_called"] else 0)
        if sequence["seqcache"] == 1 and next_id > sequence["imported_max"]:
            continue
        restart = max(next_id, sequence["imported_max"] + 1)
        # RESTART is transactional and invalidates other sessions' cached IDs.
        backend.execute(f"ALTER SEQUENCE {name} RESTART WITH {int(restart)}", connection=pg_conn)


def migrate_workflows_sqlite_to_postgres(
    sqlite_path: Path | str,
    postgres_config: DatabaseConfig,
    *,
    batch_size: int = 500,
) -> None:
    """Replace workflows for all owners from one SQLite snapshot in one PostgreSQL transaction."""
    if postgres_config.backend_type != BackendType.POSTGRESQL:
        raise ValueError("Workflow migration requires a PostgreSQL destination")
    sqlite_path = Path(sqlite_path)
    if not sqlite_path.exists():
        raise FileNotFoundError(f"Workflows SQLite database not found: {sqlite_path}")
    if batch_size < 1:
        raise ValueError("Workflow migration batch size must be positive")

    logger.info("Starting migration of workflows database")
    source_uri = f"{sqlite_path.resolve().as_uri()}?mode=ro"
    with contextlib.closing(sqlite3.connect(source_uri, uri=True)) as source:
        source.row_factory = sqlite3.Row
        source.execute("BEGIN")
        tables = _workflow_source_tables(source)
        backend = DatabaseBackendFactory.create_backend(postgres_config)
        try:
            with backend.transaction() as pg_conn:
                WorkflowsDatabase(backend=backend, schema_connection=pg_conn)
                # Exclude concurrent replacements and ordinary writers while copying.
                names = ", ".join(_WORKFLOW_TABLES)
                backend.execute(f"LOCK TABLE {names} IN SHARE ROW EXCLUSIVE MODE", connection=pg_conn)
                for name in reversed(_WORKFLOW_TABLES):
                    identifier = _escape_backend_identifier(backend, name)
                    backend.execute(f"DELETE FROM {identifier}", connection=pg_conn)  # nosec B608
                for table in tables:
                    _copy_table(source, backend, pg_conn, table, batch_size, ignore_conflicts=False)
                # The counter stores the last issued per-run number. Some older
                # sources lack it; retained events set a floor for stale rows.
                backend.execute(
                    "INSERT INTO workflow_event_counters (run_id, next_seq) "
                    "SELECT run_id, MAX(event_seq) FROM workflow_events GROUP BY run_id "
                    "ON CONFLICT (run_id) DO UPDATE SET next_seq = "
                    "GREATEST(workflow_event_counters.next_seq, EXCLUDED.next_seq)",
                    connection=pg_conn,
                )
                _advance_workflow_sequences(backend, pg_conn)
                definitions = backend.execute('SELECT COUNT(*) FROM workflows', connection=pg_conn).scalar
                runs = backend.execute('SELECT COUNT(*) FROM workflow_runs', connection=pg_conn).scalar
        finally:
            with contextlib.suppress(_MIGRATION_NONCRITICAL_EXCEPTIONS):
                backend.get_pool().close_all()

    logger.info(
        "Completed migration of workflows database ({} definitions, {} runs)",
        definitions, runs,
    )


def _introspect_sqlite_schema(
    conn: sqlite3.Connection,
    skip_tables: Iterable[str] | None = None,
) -> dict[str, TableMeta]:
    configured_skips = {name.lower() for name in (skip_tables or [])}
    tables: dict[str, TableMeta] = {}

    cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    table_names = [row[0] for row in cursor.fetchall()]

    for raw_name in table_names:
        normalized = raw_name.lower()
        if normalized.startswith('sqlite_'):
            continue
        if any(normalized.endswith(suffix) for suffix in _DEFAULT_SKIP_SUFFIXES):
            continue
        if normalized in configured_skips:
            continue

        columns_info = conn.execute(f'PRAGMA table_info("{raw_name}")').fetchall()
        if not columns_info:
            continue
        columns = [row['name'] for row in columns_info]
        pk_columns = [row['name'] for row in columns_info if row['pk']]
        sequence_columns = [
            row['name']
            for row in columns_info
            if row['pk'] and (row['type'] or '').upper().find('INT') != -1
        ]

        dependencies = set()
        fk_rows = conn.execute(f'PRAGMA foreign_key_list("{raw_name}")').fetchall()
        for fk in fk_rows:
            ref_table = fk['table'].lower()
            if ref_table and ref_table not in configured_skips:
                dependencies.add(ref_table)

        meta = TableMeta(
            name=normalized,
            source_name=raw_name,
            columns=columns,
            pg_columns=columns.copy(),
            pk_columns=pk_columns,
            sequence_columns=sequence_columns,
            dependencies=dependencies,
        )
        tables[meta.name] = meta
    return tables


def _topological_sort(tables: dict[str, TableMeta]) -> list[str]:
    indegree: dict[str, int] = dict.fromkeys(tables, 0)
    adjacency: dict[str, set[str]] = {name: set() for name in tables}

    for table in tables.values():
        for dep in table.dependencies:
            if dep not in tables:
                continue
            indegree[table.name] += 1
            adjacency.setdefault(dep, set()).add(table.name)

    queue: list[str] = [name for name, degree in indegree.items() if degree == 0]
    order: list[str] = []

    while queue:
        current = queue.pop(0)
        order.append(current)
        for neighbour in adjacency.get(current, set()):
            indegree[neighbour] -= 1
            if indegree[neighbour] == 0:
                queue.append(neighbour)

    if len(order) != len(tables):
        unresolved = {name for name, degree in indegree.items() if degree > 0}
        raise RuntimeError(f'Cycle detected in table dependencies: {unresolved}')

    return order


def _truncate_tables(
    backend: DatabaseBackend,
    pg_conn,
    insertion_order: Sequence[str],
    tables: dict[str, TableMeta],
    user_id: str | None = None,
) -> None:
    for table_name in reversed(list(insertion_order)):
        meta = tables.get(table_name)
        table_ident = _escape_backend_identifier(backend, table_name)
        user_col_ident = _escape_backend_identifier(backend, "user_id")
        has_user_id = bool(meta and any(col.lower() == "user_id" for col in meta.columns))
        if user_id and has_user_id:
            sql = f'DELETE FROM {table_ident} WHERE {user_col_ident} = %s'  # nosec B608
            params = (user_id,)
        elif user_id and not has_user_id:
            logger.info(
                'Skipping truncate for {} (no user_id column) in per-user mode',
                table_name,
            )
            continue
        else:
            sql = f'DELETE FROM {table_ident}'  # nosec B608
            params = None
        try:
            backend.execute(sql, params, connection=pg_conn)
        except _MIGRATION_NONCRITICAL_EXCEPTIONS as exc:  # pragma: no cover - defensive logging
            logger.warning('Unable to clear table {}: {}', table_name, exc)


def _copy_table(
    sqlite_conn: sqlite3.Connection,
    backend: DatabaseBackend,
    pg_conn,
    meta: TableMeta,
    batch_size: int,
    user_id: str | None = None,
    *,
    ignore_conflicts: bool = True,
) -> None:
    sqlite_column_list = ', '.join(_sqlite_quote_identifier(col) for col in meta.columns)
    sqlite_table_name = _sqlite_quote_identifier(meta.source_name)
    select_sql = f'SELECT {sqlite_column_list} FROM {sqlite_table_name}'  # nosec B608
    select_params: tuple[Any, ...] = ()
    has_user_id = any(col.lower() == "user_id" for col in meta.columns)
    if user_id and has_user_id:
        select_sql = f'{select_sql} WHERE {_sqlite_quote_identifier("user_id")} = ?'
        select_params = (user_id,)
    insert_table = _escape_backend_identifier(backend, meta.name)
    insert_columns = ', '.join(_escape_backend_identifier(backend, col) for col in meta.pg_columns)
    placeholders = ', '.join(['%s'] * len(meta.pg_columns))
    insert_sql = (
        f'INSERT INTO {insert_table} ({insert_columns}) '  # nosec B608
        f'VALUES ({placeholders})'
    )
    if ignore_conflicts:
        insert_sql += ' ON CONFLICT DO NOTHING'

    # Discover boolean columns on the target table for type coercion
    try:
        pg_columns_info = backend.get_table_info(meta.name, connection=pg_conn)
        boolean_columns = {
            (row.get('name') or '').lower()
            for row in pg_columns_info
            if isinstance(row.get('type'), str) and 'bool' in row['type'].lower()
        }
    except _MIGRATION_NONCRITICAL_EXCEPTIONS:
        boolean_columns = set()

    cursor = sqlite_conn.execute(select_sql, select_params)
    total = 0
    while True:
        rows = cursor.fetchmany(batch_size)
        if not rows:
            break
        converted_params: list[tuple] = []
        for row in rows:
            values: list = []
            for col in meta.columns:
                val = row[col]
                if col.lower() in boolean_columns and val is not None:
                    try:
                        if isinstance(val, bool):
                            coerced = val
                        elif isinstance(val, (int,)):
                            coerced = bool(val)
                        elif isinstance(val, str) and val.strip().lower() in {'0', '1', 't', 'f', 'true', 'false'}:
                            low = val.strip().lower()
                            coerced = low in {'1', 't', 'true'}
                        else:
                            coerced = bool(val)
                        values.append(coerced)
                    except _MIGRATION_NONCRITICAL_EXCEPTIONS:
                        values.append(val)
                else:
                    values.append(val)
            converted_params.append(tuple(values))
        params = converted_params
        backend.execute_many(insert_sql, params, connection=pg_conn)
        total += len(params)
    logger.info('Copied {} rows into {}', total, meta.name)


def _sync_sequences(
    backend: DatabaseBackend,
    pg_conn,
    tables: dict[str, TableMeta],
) -> None:
    for meta in tables.values():
        for column in meta.sequence_columns:
            table_ident = _escape_backend_identifier(backend, meta.name)
            column_ident = _escape_backend_identifier(backend, column)
            serial_table_name = meta.name.replace("'", "''")
            serial_column_name = column.replace("'", "''")
            sql = (
                f"SELECT setval("  # nosec B608
                f"pg_get_serial_sequence('{serial_table_name}', '{serial_column_name}'), "
                f"COALESCE((SELECT MAX({column_ident}) FROM {table_ident}), 0) + 1, false)"
            )
            try:
                backend.execute(sql, connection=pg_conn)
            except _MIGRATION_NONCRITICAL_EXCEPTIONS as exc:  # pragma: no cover - defensive logging
                logger.warning('Sequence sync failed for {}.{}: {}', meta.name, column, exc)


def _build_postgres_config_from_args(args: argparse.Namespace) -> DatabaseConfig:
    return DatabaseConfig(
        backend_type=BackendType.POSTGRESQL,
        pg_host=args.pg_host,
        pg_port=args.pg_port,
        pg_database=args.pg_database,
        pg_user=args.pg_user,
        pg_password=args.pg_password,
        pg_sslmode=args.pg_sslmode,
        pool_size=args.pg_pool_size,
        max_overflow=args.pg_max_overflow,
        connect_timeout=args.pg_timeout,
    )


def _iter_migration_targets(args: argparse.Namespace) -> Iterator[tuple[str, Path]]:
    if args.content_sqlite:
        yield 'content', Path(args.content_sqlite)
    if args.chacha_sqlite:
        yield 'chacha', Path(args.chacha_sqlite)
    if args.analytics_sqlite:
        yield 'analytics', Path(args.analytics_sqlite)
    if getattr(args, 'evaluations_sqlite', None):
        yield 'evaluations', Path(args.evaluations_sqlite)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Migrate SQLite databases to PostgreSQL.')
    parser.add_argument('--content-sqlite', help='Path to the legacy content SQLite database to migrate')
    parser.add_argument('--chacha-sqlite', help='Path to ChaChaNotes.db to migrate (optional)')
    parser.add_argument('--analytics-sqlite', help='Path to Analytics.db to migrate (optional)')
    parser.add_argument('--evaluations-sqlite', help='Path to evaluations.db to migrate (optional)')
    parser.add_argument('--workflows-sqlite', help='Path to the shared workflows.db for a full workflow import')
    parser.add_argument('--pg-host', default='localhost')
    parser.add_argument('--pg-port', default=5432, type=int)
    parser.add_argument('--pg-database', default='tldw_content')
    parser.add_argument('--pg-user', default='tldw_user')
    parser.add_argument('--pg-password', default='')
    parser.add_argument('--pg-sslmode', default='prefer')
    parser.add_argument('--pg-pool-size', default=10, type=int)
    parser.add_argument('--pg-max-overflow', default=20, type=int)
    parser.add_argument('--pg-timeout', default=10, type=int)
    parser.add_argument('--batch-size', default=500, type=int)
    parser.add_argument('--skip-table', action='append', help='Additional tables to skip')
    parser.add_argument(
        '--user-id',
        help='Optional user_id for per-user migrations (scopes truncation and copy).',
    )
    parser.add_argument('--log-level', default='INFO')

    args = parser.parse_args(argv)
    if args.workflows_sqlite is not None and args.user_id is not None:
        parser.error('--workflows-sqlite replaces workflows for all owners. Run it separately from --user-id.')
    log_level = args.log_level.upper()
    try:
        logger.level(log_level)
    except ValueError:
        log_level = "INFO"
    logger.remove()
    logger.add(sys.stderr, level=log_level)

    targets = list(_iter_migration_targets(args))
    if args.workflows_sqlite:
        workflow_path = Path(args.workflows_sqlite)
        if not workflow_path.exists():
            parser.error(f'Workflows SQLite database not found: {workflow_path}')
    if not targets and not args.workflows_sqlite:
        parser.error('At least one SQLite database path must be provided')

    config = _build_postgres_config_from_args(args)
    # Pre-initialize target PostgreSQL schemas where needed so row copy succeeds
    try:
        # Only initialize Evaluations schema if that target is requested
        if any(label == 'evaluations' for (label, _path) in targets):
            from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory as _Fac
            from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase as _Evals
            _backend = _Fac.create_backend(config)
            # Instantiate to create tables/indexes; uses provided backend
            _ = _Evals(db_path=':memory:', backend=_backend)
            with contextlib.suppress(_MIGRATION_NONCRITICAL_EXCEPTIONS):
                _backend.get_pool().close_all()
    except _MIGRATION_NONCRITICAL_EXCEPTIONS as _init_exc:  # pragma: no cover - defensive
        logger.warning('Could not pre-initialize PostgreSQL schema: {}', _init_exc)
    for label, path in targets:
        migrate_sqlite_to_postgres(
            path,
            config,
            batch_size=args.batch_size,
            skip_tables=args.skip_table,
            label=label,
            user_id=args.user_id,
        )

    if args.workflows_sqlite:
        migrate_workflows_sqlite_to_postgres(
            Path(args.workflows_sqlite),
            config,
            batch_size=args.batch_size,
        )
    return 0


if __name__ == '__main__':  # pragma: no cover - CLI entry
    raise SystemExit(main())
