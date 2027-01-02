"""
SQLite backend implementation for the database abstraction layer.

This module provides a concrete implementation of the DatabaseBackend
interface for SQLite databases, maintaining compatibility with the
existing codebase while enabling multi-backend support.
"""

import hashlib
import re
import sqlite3
import threading
import time
import urllib.parse as _url
import weakref
from collections.abc import Generator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from typing import Any, Optional, Union

from loguru import logger as _loguru_logger

from tldw_Server_API.app.core.Ingestion_Media_Processing.logging_safety import exception_type_for_log
from tldw_Server_API.app.core.Utils.backoff import is_sqlite_locked_error
from tldw_Server_API.app.core.Utils.iso_datetime import utc_iso_sort_key

from ..sql_utils import normalized_text_key
from ..sqlite_policy import configure_sqlite_connection, execute_sqlite_schema
from .base import (
    BackendFeatures,
    BackendType,
    ConnectionPool,
    ConstraintViolationError,
    DatabaseBackend,
    DatabaseConfig,
    DatabaseError,
    FTSQuery,
    QueryResult,
    TransientContentionError,
    UniqueConstraintError,
)
from .fts_translator import FTSQueryTranslator

logger = _loguru_logger

_NUMERIC_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_QUOTED_IDENTIFIER_RE = re.compile(r'^"[^"]+"$')


def _classify_sqlite_path(db_path: str) -> tuple[bool, bool]:
    """Return (is_memory, use_uri) for a SQLite path/URI."""
    raw = (db_path or "").strip()
    lowered = raw.lower()
    use_uri = lowered.startswith("file:")
    if raw == ":memory:":
        return True, False
    if use_uri and (":memory:" in lowered or "mode=memory" in lowered):
        return True, True
    return False, use_uri


def _sqlite_file_path_from_uri(db_uri: str, *, parsed: _url.ParseResult | None = None) -> Optional[Path]:
    """Extract a filesystem path from a file: URI, if present."""
    try:
        if parsed is None:
            parsed = _url.urlparse(db_uri)
    except (TypeError, ValueError):
        return None
    if parsed.scheme != "file":
        return None
    path = _url.unquote(parsed.path or "")
    if not path or path in {":memory:", "/:memory:"}:
        return None
    candidate = Path(path).expanduser()
    # file:///C:/... (or %5C-encoded backslashes) has a URI separator before the drive, not a current-drive root.
    if isinstance(candidate, PureWindowsPath) and re.match(r"^/[A-Za-z]:[\\/]", path):
        candidate = Path(path[1:])
    try:
        if not candidate.is_absolute():
            return (Path.cwd() / candidate).resolve()
        return candidate.resolve()
    except (OSError, RuntimeError, ValueError):
        return candidate


def _sqlite_allows_creation(db_path: str) -> bool:
    """Return whether the SQLite URI permits creating its file and directories."""
    if not db_path.startswith("file:"):
        return True
    mode = _url.parse_qs(_url.urlparse(db_path).query).get("mode", [""])[0]
    return mode not in {"rw", "ro"}


class SQLiteConnectionPool(ConnectionPool):
    """SQLite-specific connection pool using thread-local storage."""

    def __init__(self, db_path: str, config: DatabaseConfig):
        """
        Initialize SQLite connection pool.

        Args:
            db_path: Path to SQLite database file
            config: Database configuration
        """
        # Normalize to absolute path to avoid CWD-related open errors under tests.
        # Detect in-memory/URI databases and avoid path resolution.
        self._is_memory, self._use_uri = _classify_sqlite_path(db_path)
        try:
            if self._is_memory or self._use_uri:
                self.db_path = db_path
            else:
                self.db_path = str(Path(db_path).resolve())
        except (OSError, RuntimeError, ValueError):
            self.db_path = db_path
        self.config = config
        self._local = threading.local()
        self._connections: dict[int, sqlite3.Connection] = {}
        self._thread_refs: dict[int, weakref.ReferenceType[threading.Thread]] = {}
        self._lock = threading.RLock()
        self._closed = False

    def _prune_dead_threads(self) -> None:
        """Close connections owned by threads that have exited."""
        with self._lock:
            stale_ids: list[int] = []
            for tid, ref in self._thread_refs.items():
                thread_obj = ref()
                if thread_obj is None or not thread_obj.is_alive():
                    stale_ids.append(tid)
            for tid in stale_ids:
                conn = self._connections.pop(tid, None)
                if conn:
                    with suppress(OSError, RuntimeError, sqlite3.Error):
                        conn.close()
                self._thread_refs.pop(tid, None)

    def get_connection(self) -> sqlite3.Connection:
        """Get a thread-local connection."""
        if self._closed:
            raise DatabaseError("Connection pool is closed")
        thread_id = threading.get_ident()
        self._prune_dead_threads()

        # Check if we have a connection for this thread
        if not hasattr(self._local, 'connection') or self._local.connection is None:
            with self._lock:
                if thread_id not in self._connections or self._connections[thread_id] is None:
                    conn = self._create_connection()
                    self._connections[thread_id] = conn
                    self._local.connection = conn
                    # Media can open this handle before a schema check ever sees it.
                    self._local.opened_file = self._file_identity()
                    self._thread_refs[thread_id] = weakref.ref(threading.current_thread())
                else:
                    self._local.connection = self._connections[thread_id]

        connection: sqlite3.Connection = self._local.connection
        return connection

    def _resolved_file_path(self) -> Path | None:
        if self._is_memory:
            return None
        return _sqlite_file_path_from_uri(self.db_path) if self._use_uri else Path(self.db_path)

    def _file_identity(self) -> tuple[str, int, int] | None:
        path = self._resolved_file_path()
        if path is None:
            return None
        try:
            stat = path.stat()
        except OSError:
            # A missing or inaccessible path cannot be used to memoize schema setup.
            return None
        return str(path), stat.st_dev, stat.st_ino

    def verify_file_identity(self) -> tuple[str, int, int] | None:
        """Return the current file identity, retiring a replaced handle before schema checks."""
        if self._resolved_file_path() is None:
            return None
        connection = self.get_connection()
        current = self._file_identity()
        if current is not None and current == getattr(self._local, "opened_file", None):
            return current
        if connection.in_transaction:
            raise DatabaseError("SQLite database was replaced during an active transaction")
        self.clear_thread_local_connection()
        self.get_connection()
        current = self._file_identity()
        if current is None or current != self._local.opened_file:
            raise DatabaseError("SQLite database changed during connection setup")
        return current

    def _create_connection(self) -> sqlite3.Connection:
        """Create a new SQLite connection with optimal settings."""
        # Ensure database directory exists for file-backed DBs
        if not self._is_memory and _sqlite_allows_creation(self.db_path):
            try:
                dbp = _sqlite_file_path_from_uri(self.db_path) if self._use_uri else Path(self.db_path)
                if dbp and dbp.parent and not dbp.parent.exists():
                    dbp.parent.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass

        conn = sqlite3.connect(
            self.db_path,
            check_same_thread=False,
            isolation_level=None,  # Autocommit mode
            uri=self._use_uri,
        )

        try:
            # Set row factory for dict-like access
            conn.row_factory = sqlite3.Row

            configure_sqlite_connection(
                conn,
                use_wal=bool(self.config.sqlite_wal_mode),
                synchronous="NORMAL" if self.config.sqlite_wal_mode else None,
                foreign_keys=bool(self.config.sqlite_foreign_keys),
                busy_timeout_ms=10000,
                cache_size=-2000,
            )

            def history_sha256(value: Any) -> str | None:
                if value is None:
                    return None
                return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else bytes(value)).hexdigest()

            # Register once on the real handle before any statement can use it.
            conn.create_function("h1_sha256", 1, history_sha256, deterministic=True)
            # Built-in SQLite date functions round timestamps to milliseconds.
            conn.create_function("tldw_utc_timestamp", 1, utc_iso_sort_key, deterministic=True)
            # SQLite's built-in LOWER handles ASCII only.
            conn.create_function(
                "tldw_unicode_lower", 1, lambda s: s.lower() if s is not None else None, deterministic=True
            )
            conn.create_function("tldw_normalized_text_key", 1, normalized_text_key, deterministic=True)
        except BaseException:
            conn.close()
            raise
        return conn

    def return_connection(self, connection: sqlite3.Connection) -> None:
        """SQLite connections are thread-local, no action needed."""
        pass

    def invalidate_connection(self, connection: sqlite3.Connection) -> None:
        """Close a failed handle and remove its matching current-thread cache entry.

        A different current handle remains cached and usable. Matching cached
        handles use ``clear_thread_local_connection()``: ordinary close failures
        are logged by exception type, and the handle is detached to prevent reuse
        even if the underlying resource could not be closed.

        Args:
            connection: SQLite handle borrowed on the calling thread, or an
                uncached handle owned by the caller. Do not reuse it afterward.

        Returns:
            None.

        Raises:
            Exception: Close errors for uncached handles propagate unchanged.
            BaseException: Process-control exceptions during cached close, such
                as KeyboardInterrupt, propagate after the handle is detached.
        """
        with self._lock:
            if self._connections.get(threading.get_ident()) is connection:
                self.clear_thread_local_connection()
            else:
                connection.close()

    def clear_thread_local_connection(self) -> None:
        """Close and detach the current thread's cached connection.

        Ordinary exceptions from close are logged with connection/thread context
        and exception type. The failed handle is still detached so subsequent borrows
        create a fresh connection; its underlying resource may remain open. This
        method does not retry or reuse that handle.

        Returns:
            None.

        Raises:
            BaseException: Process-control exceptions during close, such as
                KeyboardInterrupt, propagate after the handle is detached.
        """
        thread_id = threading.get_ident()
        with self._lock:
            try:
                conn = self._connections.get(thread_id)
                if conn:
                    try:
                        conn.close()
                    except Exception as exc:  # noqa: BLE001 - detach after any ordinary close failure
                        logger.error(  # noqa: TRY400 - privacy boundary excludes exception details
                            "Failed to close rejected SQLite connection {connection_id} "
                            "on thread {thread_id}; detaching it to prevent reuse (error_type={error_type})",
                            connection_id=id(conn), thread_id=thread_id,
                            error_type=exception_type_for_log(exc),
                        )
            finally:
                self._connections.pop(thread_id, None)
                self._thread_refs.pop(thread_id, None)
                self._local.connection = None
                self._local.opened_file = None

    @contextmanager
    def connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Context manager for connection handling."""
        conn = self.get_connection()
        try:
            yield conn
        except Exception as e:
            logger.error("SQLite connection context failed (error_type={})", exception_type_for_log(e))  # noqa: TRY400 - no exception data
            raise

    def close_all(self) -> None:
        """Close the pool and the connections no other live thread is using.

        Connections are thread-local and opened with ``check_same_thread=False``,
        which does not serialize them: closing one from here while its owning
        thread is mid-statement segfaults the interpreter (CI shutdown did this
        to a background loop). This thread's connection and those of exited
        threads close now; another live thread's connection is released from the
        pool and closes when that thread drops it. New checkouts are refused.
        """
        current_thread_id = threading.get_ident()
        with self._lock:
            self._closed = True
            for thread_id, conn in self._connections.items():
                if not conn:
                    continue
                owner_ref = self._thread_refs.get(thread_id)
                owner = owner_ref() if owner_ref is not None else None
                if thread_id != current_thread_id and owner is not None and owner.is_alive():
                    continue
                try:
                    conn.close()
                except (OSError, RuntimeError, sqlite3.Error) as e:
                    logger.error(  # noqa: TRY400 - no exception data
                        "SQLite connection close failed (error_type={})", exception_type_for_log(e)
                    )
            self._connections.clear()
            self._thread_refs.clear()

    def get_stats(self) -> dict[str, Any]:
        """Get pool statistics."""
        self._prune_dead_threads()
        with self._lock:
            active = len([c for c in self._connections.values() if c])
            # Keep "active_threads" for backward compatibility; prefer "active_connections"
            return {
                "total_connections": len(self._connections),
                "active_connections": active,
                "active_threads": active,  # deprecated alias
                "closed": self._closed,
                "db_path": self.db_path,
            }


class SQLiteBackend(DatabaseBackend):
    """SQLite implementation of the database backend."""

    def __init__(self, config: DatabaseConfig):
        super().__init__(config)
        self._pool_lock = threading.Lock()
        self._retired = False

    @classmethod
    @contextmanager
    def open_existing(cls, config: DatabaseConfig) -> Generator["SQLiteBackend | None", None, None]:
        """Borrow a file-backed database without creating it or bootstrapping its schema."""
        path = Path(config.sqlite_path).absolute() if config.sqlite_path else None
        if path is None or not path.is_file():
            yield None
            return
        backend = cls(replace(config, sqlite_path=f"{path.as_uri()}?mode=rw"))
        pool = backend.get_pool()
        try:
            try:
                pool.get_connection()
            except sqlite3.Error as exc:
                raise DatabaseError("Could not open existing SQLite database") from exc
            yield backend
        finally:
            pool.close_all()

    @property
    def backend_type(self) -> BackendType:
        """Get the backend type."""
        return BackendType.SQLITE

    def _get_features(self) -> BackendFeatures:
        """Get SQLite feature support."""
        return BackendFeatures(
            full_text_search=True,  # FTS5
            json_support=True,       # JSON1 extension
            array_support=False,     # No native arrays
            window_functions=True,   # Since 3.25.0
            cte_support=True,        # Common Table Expressions
            partial_indexes=True,    # Since 3.8.0
            generated_columns=True,  # Since 3.31.0
            upsert_support=True,     # INSERT OR REPLACE
            returning_clause=True,   # Since 3.35.0
            listen_notify=False      # No LISTEN/NOTIFY
        )

    def connect(self) -> sqlite3.Connection:
        """Create a new SQLite connection."""
        if not self.config.sqlite_path:
            raise DatabaseError("SQLite path not configured")
        raw_path = self.config.sqlite_path
        # Handle in-memory/URI DB distinctly
        is_memory, use_uri = _classify_sqlite_path(raw_path)

        # Ensure database directory exists for file-backed DBs
        if not is_memory and _sqlite_allows_creation(raw_path):
            if use_uri:
                db_path = _sqlite_file_path_from_uri(raw_path)
                if db_path is not None:
                    db_path.parent.mkdir(parents=True, exist_ok=True)
            else:
                db_path = Path(raw_path)
                db_path.parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(
            raw_path if use_uri or is_memory else str(db_path),
            check_same_thread=False,
            isolation_level=None,
            uri=use_uri,
        )

        try:
            conn.row_factory = sqlite3.Row

            configure_sqlite_connection(
                conn,
                use_wal=bool(self.config.sqlite_wal_mode),
                synchronous="NORMAL" if self.config.sqlite_wal_mode else None,
                foreign_keys=bool(self.config.sqlite_foreign_keys),
                busy_timeout_ms=10000,
            )
        except BaseException:
            conn.close()
            raise

        return conn

    def disconnect(self, connection: sqlite3.Connection) -> None:
        """Close a SQLite connection."""
        if connection:
            connection.close()

    @contextmanager
    def transaction(self, connection: Optional[sqlite3.Connection] = None) -> Generator[sqlite3.Connection, None, None]:
        """SQLite transaction context manager.

        Uses explicit BEGIN IMMEDIATE/COMMIT/ROLLBACK and guards with in_transaction to
        avoid errors when statements (e.g., executescript) implicitly end a txn.
        """
        conn = connection or self.get_pool().get_connection()

        started = False

        def _rollback() -> None:
            if not started or not getattr(conn, "in_transaction", False):
                return
            try:
                conn.execute("ROLLBACK")
            except BaseException as rollback_exc:  # noqa: BLE001
                logger.bind(exception_type=type(rollback_exc).__name__).warning(
                    "SQLite transaction rollback failed"
                )

        try:
            if not getattr(conn, "in_transaction", False):
                conn.execute("BEGIN IMMEDIATE")
                started = True
        except BaseException as exc:  # noqa: BLE001
            if not isinstance(exc, Exception):
                raise
            logger.bind(exception_type=type(exc).__name__).error(
                "SQLite transaction begin failed"
            )
            raise DatabaseError("SQLite transaction begin failed") from None
        try:
            yield conn
        except BaseException:  # noqa: BLE001
            _rollback()
            raise
        if started and getattr(conn, "in_transaction", False):
            try:
                conn.execute("COMMIT")
            except BaseException as exc:  # noqa: BLE001
                _rollback()
                if not isinstance(exc, Exception):
                    raise
                logger.bind(exception_type=type(exc).__name__).error(
                    "SQLite transaction commit failed"
                )
                raise DatabaseError(
                    "SQLite transaction commit failed"
                ) from None

    def get_pool(self) -> ConnectionPool:
        """Get or create the connection pool."""
        if self._retired:
            raise DatabaseError("SQLite backend has been retired")
        if self._pool is None:
            with self._pool_lock:
                if self._retired:
                    raise DatabaseError("SQLite backend has been retired")
                if self._pool is None:
                    if not self.config.sqlite_path:
                        raise DatabaseError("SQLite path not configured")
                    self._pool = SQLiteConnectionPool(self.config.sqlite_path, self.config)
        return self._pool

    def execute(
        self,
        query: str,
        params: Optional[Union[tuple, list, dict]] = None,
        connection: Optional[sqlite3.Connection] = None,
        *,
        log_errors: bool = True,
    ) -> QueryResult:
        """Execute a query and return results."""
        start_time = time.time()
        constraint_failure = False
        unique_failure = False
        contention_failure = False

        conn = connection or self.get_pool().get_connection()

        try:
            cursor = conn.cursor()

            if params:
                cursor.execute(query, params)
            else:
                cursor.execute(query)

            # Determine whether to fetch rows: any statement that returns rows
            if cursor.description is not None:
                rows = cursor.fetchall()
                result_rows = [dict(row) for row in rows]
            else:
                result_rows = []

            execution_time = time.time() - start_time

            return QueryResult(
                rows=result_rows,
                rowcount=cursor.rowcount,
                lastrowid=cursor.lastrowid,
                description=cursor.description,
                execution_time=execution_time
            )

        except sqlite3.Error as e:
            logger.bind(exception_type=type(e).__name__).error(
                "SQLite query execution failed"
            )
            # The CLASS of failure only. sqlite3.IntegrityError covers CHECK, NOT NULL,
            # FOREIGN KEY and UNIQUE. The raise stays outside this except block so the
            # driver exception is never chained; the message is unchanged.
            constraint_failure = isinstance(e, sqlite3.IntegrityError)
            unique_failure = (
                constraint_failure
                and getattr(e, "sqlite_errorcode", None) == sqlite3.SQLITE_CONSTRAINT_UNIQUE
            )
            contention_failure = is_sqlite_locked_error(e)

        if unique_failure:
            raise UniqueConstraintError("SQLite query execution failed")
        if constraint_failure:
            raise ConstraintViolationError("SQLite query execution failed")
        if contention_failure:
            raise TransientContentionError("SQLite query execution failed")
        raise DatabaseError("SQLite query execution failed")

    def execute_many(
        self,
        query: str,
        params_list: Sequence[Union[tuple, list, dict]],
        connection: Optional[sqlite3.Connection] = None
    ) -> QueryResult:
        """Execute a query multiple times with different parameters."""
        start_time = time.time()

        conn = connection or self.get_pool().get_connection()

        try:
            cursor = conn.cursor()
            cursor.executemany(query, params_list)

            execution_time = time.time() - start_time

            return QueryResult(
                rows=[],
                rowcount=cursor.rowcount,
                lastrowid=cursor.lastrowid,
                description=cursor.description,
                execution_time=execution_time
            )

        except sqlite3.Error as e:
            logger.bind(exception_type=type(e).__name__).error(
                "SQLite batch execution failed"
            )
            raise DatabaseError("SQLite batch execution failed") from None

    def create_tables(self, schema: str, connection: Optional[sqlite3.Connection] = None) -> None:
        """Create tables without committing an active caller transaction."""
        conn = connection or self.get_pool().get_connection()

        try:
            execute_sqlite_schema(conn, schema)
        except sqlite3.Error as e:
            logger.error("SQLite schema creation failed (error_type={})", exception_type_for_log(e))  # noqa: TRY400 - privacy boundary excludes exception details
            raise DatabaseError(f"Failed to create schema: {e}") from e

    def table_exists(self, table_name: str, connection: Optional[sqlite3.Connection] = None) -> bool:
        """Check if a table exists."""
        query = """
            SELECT name FROM sqlite_master
            WHERE type='table' AND name=?
        """
        result = self.execute(query, (table_name,), connection)
        return len(result.rows) > 0

    def get_table_info(
        self,
        table_name: str,
        connection: Optional[sqlite3.Connection] = None
    ) -> list[dict[str, Any]]:
        """Get information about a table's columns."""
        query = f"PRAGMA table_info({self.escape_identifier(table_name)})"
        result = self.execute(query, connection=connection)

        # Convert to standard format
        columns = []
        for row in result.rows:
            columns.append({
                "name": row["name"],
                "type": row["type"],
                "nullable": not row["notnull"],
                "default": row["dflt_value"],
                "primary_key": bool(row["pk"])
            })

        return columns

    def create_fts_table(
        self,
        table_name: str,
        source_table: str,
        columns: list[str],
        connection: Optional[sqlite3.Connection] = None
    ) -> None:
        """Create a FTS5 virtual table."""
        self.features.require("full_text_search")

        # Build FTS5 table creation query
        columns_str = ", ".join([self.escape_identifier(c) for c in columns])
        query = f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS {self.escape_identifier(table_name)}
            USING fts5({columns_str}, content='{source_table}')
        """

        try:
            self.execute(query, connection=connection)

            self._ensure_fts_triggers(
                table_name=table_name,
                source_table=source_table,
                columns=columns,
                connection=connection,
            )
            # Rebuild index from content table to avoid duplicate rowids on re-init.
            fts_table_ident = self.escape_identifier(table_name)
            rebuild_query_template = "INSERT INTO {table}({table}) VALUES('rebuild')"
            rebuild_query = rebuild_query_template.format(table=fts_table_ident)  # nosec B608
            self.execute(rebuild_query, connection=connection)

        except sqlite3.Error as e:
            logger.exception(f"FTS table creation failed: {e}")
            raise DatabaseError(f"Failed to create FTS table: {e}") from e

    def _ensure_fts_triggers(
        self,
        *,
        table_name: str,
        source_table: str,
        columns: list[str],
        connection: Optional[sqlite3.Connection] = None,
    ) -> None:
        """Create FTS sync triggers for external-content tables (SQLite)."""
        if not columns:
            return

        fts_table_ident = self.escape_identifier(table_name)
        source_table_ident = self.escape_identifier(source_table)
        columns_ident = [self.escape_identifier(col) for col in columns]
        columns_str = ", ".join(columns_ident)
        new_values = ", ".join([f"new.{self.escape_identifier(col)}" for col in columns])
        old_values = ", ".join([f"old.{self.escape_identifier(col)}" for col in columns])

        trigger_base = f"{table_name}_fts_sync"
        insert_trigger = self.escape_identifier(f"{trigger_base}_ai")
        update_trigger = self.escape_identifier(f"{trigger_base}_au")
        delete_trigger = self.escape_identifier(f"{trigger_base}_ad")
        fts_column_ident = self.escape_identifier(table_name)

        insert_sql_template = """
        CREATE TRIGGER IF NOT EXISTS {insert_trigger}
        AFTER INSERT ON {source_table_ident} BEGIN
            INSERT INTO {fts_table_ident}(rowid, {columns_str})
            VALUES (new.rowid, {new_values});
        END;
        """
        insert_sql = insert_sql_template.format_map(locals())  # nosec B608
        delete_sql_template = """
        CREATE TRIGGER IF NOT EXISTS {delete_trigger}
        AFTER DELETE ON {source_table_ident} BEGIN
            INSERT INTO {fts_table_ident}({fts_column_ident}, rowid, {columns_str})
            VALUES ('delete', old.rowid, {old_values});
        END;
        """
        delete_sql = delete_sql_template.format_map(locals())  # nosec B608
        update_sql_template = """
        CREATE TRIGGER IF NOT EXISTS {update_trigger}
        AFTER UPDATE ON {source_table_ident} BEGIN
            INSERT INTO {fts_table_ident}({fts_column_ident}, rowid, {columns_str})
            VALUES ('delete', old.rowid, {old_values});
            INSERT INTO {fts_table_ident}(rowid, {columns_str})
            VALUES (new.rowid, {new_values});
        END;
        """
        update_sql = update_sql_template.format_map(locals())  # nosec B608

        self.execute(insert_sql, connection=connection)
        self.execute(delete_sql, connection=connection)
        self.execute(update_sql, connection=connection)

    def fts_search(
        self,
        fts_query: FTSQuery,
        connection: Optional[sqlite3.Connection] = None
    ) -> QueryResult:
        """Perform a FTS5 search."""
        self.features.require("full_text_search")

        if not fts_query.table:
            raise DatabaseError("FTS table name required")

        # Build the FTS query
        query_parts = [f"SELECT * FROM {self.escape_identifier(fts_query.table)}"]  # nosec B608
        params = []

        # Add MATCH clause
        query_parts.append(f"WHERE {self.escape_identifier(fts_query.table)} MATCH ?")
        normalized_query = (
            FTSQueryTranslator.normalize_query(fts_query.query_text, "sqlite")
            or fts_query.query_text
        )
        params.append(normalized_query)

        # Add additional filters
        for key, value in fts_query.filters.items():
            query_parts.append(f"AND {self.escape_identifier(key)} = ?")
            params.append(value)

        # Add ORDER BY using bm25() by default for better relevance
        rank_expression = self._safe_fts_rank_expression(fts_query)
        if fts_query.rank_expression and rank_expression is None:
            logger.warning(
                'Ignoring unsafe FTS rank_expression for table {}',
                fts_query.table,
            )
        if rank_expression:
            query_parts.append(f"ORDER BY {rank_expression}")
        else:
            # bm25 returns lower scores for more relevant rows; sort ASC
            query_parts.append(
                f"ORDER BY bm25({self.escape_identifier(fts_query.table)}) ASC"
            )

        # Add LIMIT/OFFSET
        if fts_query.limit:
            query_parts.append(f"LIMIT {fts_query.limit}")
        if fts_query.offset:
            query_parts.append(f"OFFSET {fts_query.offset}")

        query = " ".join(query_parts)

        return self.execute(query, tuple(params), connection)

    def update_fts_index(
        self,
        table_name: str,
        connection: Optional[sqlite3.Connection] = None
    ) -> None:
        """Update the FTS5 index (rebuild if needed)."""
        query = f"INSERT INTO {self.escape_identifier(table_name)}({self.escape_identifier(table_name)}) VALUES('rebuild')"  # nosec B608
        self.execute(query, connection=connection)

    def escape_identifier(self, identifier: str) -> str:
        """Escape a SQLite identifier."""
        # SQLite uses double quotes for identifiers
        escaped = identifier.replace('"', '""')
        return f'"{escaped}"'

    def _safe_fts_rank_expression(self, fts_query: FTSQuery) -> Optional[str]:
        expr = (fts_query.rank_expression or "").strip()
        if not expr or not fts_query.table:
            return None

        direction = None
        parts = expr.rsplit(None, 1)
        if len(parts) == 2 and parts[1].upper() in {"ASC", "DESC"}:
            expr_core = parts[0].strip()
            direction = parts[1].upper()
        else:
            expr_core = expr

        bm25_match = re.match(r"^bm25(?:\((.*)\))?$", expr_core, re.IGNORECASE)
        if bm25_match:
            inner = (bm25_match.group(1) or "").strip()
            weights: list[str] = []
            if inner:
                tokens = [token.strip() for token in inner.split(",") if token.strip()]
                if tokens and (_IDENTIFIER_RE.match(tokens[0]) or _QUOTED_IDENTIFIER_RE.match(tokens[0])):
                    tokens = tokens[1:]
                for token in tokens:
                    if not _NUMERIC_RE.fullmatch(token):
                        return None
                weights = tokens

            expr_safe = f"bm25({self.escape_identifier(fts_query.table)}"
            if weights:
                expr_safe += ", " + ", ".join(weights)
            expr_safe += ")"
            if direction:
                expr_safe += f" {direction}"
            return expr_safe

        if _IDENTIFIER_RE.match(expr_core):
            expr_safe = self.escape_identifier(expr_core)
            if direction:
                expr_safe += f" {direction}"
            return expr_safe

        return None

    def get_last_insert_id(self, connection: Optional[sqlite3.Connection] = None) -> Optional[int]:
        """Get the last inserted row ID."""
        result = self.execute("SELECT last_insert_rowid()", connection=connection)
        last_insert_id: int | None = result.scalar
        return last_insert_id

    def vacuum(self, connection: Optional[sqlite3.Connection] = None) -> None:
        """Vacuum the SQLite database."""
        self.execute("VACUUM", connection=connection)

    @property
    def database_file_path(self) -> Optional[Path]:
        """Resolve the configured file or URI without opening a connection or creating a WAL."""
        raw = self.config.sqlite_path
        if not raw:
            return None
        is_memory, use_uri = _classify_sqlite_path(raw)
        if is_memory:
            return None
        return _sqlite_file_path_from_uri(raw) if use_uri else Path(raw).resolve()

    def get_database_size(self, connection: Optional[sqlite3.Connection] = None) -> int:
        """Get the database size in bytes."""
        db_path = self.database_file_path
        if db_path and db_path.exists():
            return db_path.stat().st_size
        return 0

    def export_schema(self, connection: Optional[sqlite3.Connection] = None) -> str:
        """Export the database schema as SQL."""
        query = """
            SELECT sql FROM sqlite_master
            WHERE type IN ('table', 'index', 'trigger', 'view')
            AND sql IS NOT NULL
            ORDER BY type, name
        """
        result = self.execute(query, connection=connection)

        schema_parts = []
        for row in result.rows:
            if row["sql"]:
                schema_parts.append(row["sql"] + ";")

        return "\n\n".join(schema_parts)

    def export_data(
        self,
        table_name: str,
        connection: Optional[sqlite3.Connection] = None
    ) -> Generator[dict[str, Any], None, None]:
        """Export data from a table."""
        query = f"SELECT * FROM {self.escape_identifier(table_name)}"  # nosec B608

        conn = connection or self.get_pool().get_connection()

        cursor = conn.cursor()
        cursor.execute(query)

        # Get column names
        columns = [desc[0] for desc in cursor.description]

        # Yield rows as dictionaries
        for row in cursor:
            yield dict(zip(columns, row))

    def import_data(
        self,
        table_name: str,
        data: list[dict[str, Any]],
        connection: Optional[sqlite3.Connection] = None
    ) -> int:
        """Import data into a table."""
        if not data:
            return 0

        # Get column names from first row
        columns = list(data[0].keys())
        columns_str = ", ".join([self.escape_identifier(col) for col in columns])
        placeholders = ", ".join(["?" for _ in columns])

        query = f"""
            INSERT OR REPLACE INTO {self.escape_identifier(table_name)} ({columns_str})
            VALUES ({placeholders})
        """

        # Convert dicts to tuples
        params_list = [tuple(row.get(col) for col in columns) for row in data]

        result = self.execute_many(query, params_list, connection)
        return result.rowcount
