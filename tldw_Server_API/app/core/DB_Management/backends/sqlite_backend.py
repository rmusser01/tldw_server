"""
SQLite backend implementation for the database abstraction layer.

This module provides a concrete implementation of the DatabaseBackend
interface for SQLite databases, maintaining compatibility with the
existing codebase while enabling multi-backend support.
"""

import hashlib
import operator
import re
import sqlite3
import threading
import time
import urllib.parse as _url
import weakref
from collections.abc import Generator, Iterable, Sequence
from contextlib import contextmanager, suppress
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from types import GetSetDescriptorType
from typing import Any, Optional, Union, cast

from loguru import logger as _loguru_logger
from sqlglot.dialects import Dialect
from sqlglot.errors import TokenError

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
from .publication_control import PublicationControl, PublicationControlError, guard_publication_lifecycle

logger = _loguru_logger

_NUMERIC_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_QUOTED_IDENTIFIER_RE = re.compile(r'^"[^"]+"$')
_SQLITE_FTS_CHECKPOINT_NAME = "tldw_fts_checkpoint"
_SQLITE_WRITE_ACTIONS = frozenset({sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE})
_SQLITE_FTS_SHADOW_ACTIONS = _SQLITE_WRITE_ACTIONS | {sqlite3.SQLITE_READ}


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


class _PublicationSQLiteCursor(sqlite3.Cursor):
    """Retained cursors consult their connection's live generation fence."""

    connection: "_PublicationSQLiteConnection"

    def execute(self, *args, **kwargs):
        """Dispatch with current-command refusal attribution."""
        with self.connection._publication_dispatch():
            return self._publication_execute(*args, **kwargs)

    def _publication_execute(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        """Native delegate also used by a connection's single dispatch."""
        args, returning = self.connection._publication_bindings(args, kwargs)
        cursor = sqlite3.Cursor.execute(self, *args, **kwargs)
        if returning and cursor.description is not None:
            control = self.connection._publication_control
            if control is not None:
                # RETURNING executes the write before yielding rows, but reports counts later.
                control.confirm_sqlite_fts_writes(True)
        return cursor

    def executemany(self, *args, **kwargs):
        """Preserve native batches while fencing structured control actions."""
        with self.connection._publication_dispatch():
            return self._publication_executemany(*args, **kwargs)

    def _publication_executemany(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        """Snapshot the entire finite batch before its first native row."""
        args, _ = self.connection._publication_bindings(args, kwargs, many=True)
        return sqlite3.Cursor.executemany(self, *args, **kwargs)

    def executescript(self, *args, **kwargs):
        """Refuse before SQLite's implicit commit or first script effect."""
        self.connection._check_publication_control("script")
        return super().executescript(*args, **kwargs)

    def fetchone(self, *args, **kwargs):
        """Validate the live generation around native row stepping."""
        with self.connection._publication_dispatch():
            return super().fetchone(*args, **kwargs)

    def fetchmany(self, *args, **kwargs):
        """Preserve native size/default semantics while guarding row stepping."""
        with self.connection._publication_dispatch():
            return super().fetchmany(*args, **kwargs)

    def fetchall(self, *args, **kwargs):
        """Validate the live generation around native result exhaustion."""
        with self.connection._publication_dispatch():
            return super().fetchall(*args, **kwargs)

    def close(self, *args, **kwargs):
        """Fence native reset/finalization, not merely statement execution."""
        with self.connection._publication_dispatch():
            return super().close(*args, **kwargs)

    def __iter__(self):
        """An iterator request consults the same live record as stepping."""
        with self.connection._publication_dispatch():
            return super().__iter__()

    def __next__(self):
        """Retained iterators cannot step an invalidated generation."""
        with self.connection._publication_dispatch():
            if self.connection._publication_control is None:
                return super().__next__()
            factory = self.row_factory

            def box(cursor, values):
                cursor.row_factory = factory
                return (values if factory is None else factory(cursor, values),)

            self.row_factory = box
            try:
                row = super().fetchone()
            finally:
                if self.row_factory is box:
                    self.row_factory = factory
            if row is not None:
                return row[0]
        raise StopIteration


class _PublicationSQLiteConnection(sqlite3.Connection):
    """Factory-created SQLite connection with tracked authorizer provenance."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._publication_control: PublicationControl | None = None
        self._publication_pool: SQLiteConnectionPool | None = None
        self._publication_authorizer = None
        self._publication_trace_callback: Any = None
        self._publication_progress_handler: Any = None
        self._publication_capable = True
        self._refresh_publication_authorizer()

    @contextmanager
    def _publication_dispatch(self):
        control = self._publication_control
        if control is None:
            yield
            return
        with control.dispatch_scope(self):
            changes_before = self.total_changes
            rows_changed = False
            try:
                yield
            except BaseException as exc:
                # Automatic rollback is not an authorizer control action. Record
                # its loss even when the caller catches the original driver error.
                if isinstance(exc, sqlite3.Error) and not self.in_transaction:
                    control.native_outcome = "rolled_back"
                control.validate_generation(self)
                if isinstance(exc, sqlite3.Error) and control.control_violation:
                    raise PublicationControlError() from None
                raise
            else:
                if not control.validate_generation(self) or control.control_violation:
                    raise PublicationControlError() from None
                rows_changed = self.total_changes > changes_before
            finally:
                control.confirm_sqlite_fts_writes(rows_changed)

    def _check_publication_control(self, operation):
        control = self._publication_control
        if control is not None and not control.allow_control(self, operation):
            raise PublicationControlError() from None

    def _publication_bindings(
        self, args: tuple[Any, ...], kwargs: dict[str, Any], *, many: bool = False
    ) -> tuple[tuple[Any, ...], bool]:
        """Own native inputs and identify real RETURNING before driver dispatch."""
        if self._publication_control is None:
            return args, False
        if kwargs or len(args) not in ((2,) if many else (1, 2)):
            self._check_publication_control("binding")
        sql = args[0]
        if type(sql) is not str:
            self._check_publication_control("binding")
        try:
            dialect = Dialect.get_or_raise("sqlite")
            # SQLite line comments end at LF, not CR; normalize classification only.
            tokens = dialect.tokenize(sql.replace("\r", " "))
            index = 0
            while index + 1 < len(tokens):
                tail = tokens[index + 1]
                # Literals span their quotes; opaque tails exceed their final-token span.
                if (
                    tokens[index].token_type.name in {"COMMAND", "REPLACE"}
                    and tail.token_type.name == "STRING"
                    and len(tail.text) > tail.end - tail.start + 1
                ):
                    tokens[index + 1 : index + 2] = dialect.tokenize(tail.text)
                index += 1
        except TokenError:
            self._check_publication_control("binding")
        named = False
        returning = False
        for index, token in enumerate(tokens):
            kind = token.token_type.name
            if kind in {"STRING", "IDENTIFIER"}:
                continue
            if kind == "RETURNING":
                returning = True
            if kind in {"COLON", "PARAMETER"} or token.text.startswith("$"):
                named = True
            if token.text.startswith("$") and index + 1 < len(tokens):
                following = tokens[index + 1]
                if following.start == token.end + 1 and following.token_type.name in {"DCOLON", "L_PAREN"}:
                    self._check_publication_control("binding")

        def snapshot(parameters: Any) -> tuple[Any, ...] | dict[str, Any]:
            values: Iterable[object]
            if type(parameters) is dict:
                items = tuple(parameters.items())
                if any(type(key) is not str for key, _ in items):
                    self._check_publication_control("binding")
                values = (value for _, value in items)
            elif type(parameters) is tuple or type(parameters) is list:
                if named:
                    self._check_publication_control("binding")
                owned = tuple(parameters)
                values = owned
            else:
                self._check_publication_control("binding")
            for value in values:
                if not (
                    value is None
                    or type(value) is int
                    or type(value) is float
                    or type(value) is str
                    or type(value) is bytes
                ):
                    self._check_publication_control("binding")
            return dict(items) if type(parameters) is dict else owned

        parameters = args[1] if len(args) == 2 else ()
        if many:
            if type(parameters) is not tuple and type(parameters) is not list:
                self._check_publication_control("binding")
            return (sql, tuple(snapshot(row) for row in tuple(parameters))), False
        return (sql, snapshot(parameters)), returning and tokens[0].text.upper() != "EXPLAIN"

    def _authorizer_dispatch(self, action, arg1, arg2, database, trigger):
        control = self._publication_control
        decision = sqlite3.SQLITE_OK
        if self._publication_authorizer is not None:
            if control is None:
                decision = self._publication_authorizer(action, arg1, arg2, database, trigger)
            else:
                with control.callback_scope():
                    result = self._publication_authorizer(action, arg1, arg2, database, trigger)
                    if type(result) is int and result in (
                        sqlite3.SQLITE_OK,
                        sqlite3.SQLITE_DENY,
                        sqlite3.SQLITE_IGNORE,
                    ):
                        decision = result
                    else:
                        control.refuse()
                        decision = sqlite3.SQLITE_DENY
                    # A non-exact result may finalize when our reference drops.
                    del result
        if control is not None and control.sqlite_fts_checkpoint_active:
            # Only FTS5 engine work from the fixed nested checkpoint is permitted.
            if trigger is None and (
                (action == sqlite3.SQLITE_SAVEPOINT and arg1 in {"BEGIN", "RELEASE"} and arg2 == _SQLITE_FTS_CHECKPOINT_NAME and database is None)
                or (action == sqlite3.SQLITE_SELECT and database is None)
                or (action == sqlite3.SQLITE_PRAGMA and database == "main" and arg1 == "data_version" and arg2 is None)
                or (action in _SQLITE_FTS_SHADOW_ACTIONS and database == "main" and control.sqlite_fts_shadow_is_touched(arg1))
            ) and control.authorize_owner(self, "fts_checkpoint", decision):
                return sqlite3.SQLITE_OK
            control.refuse()
            return sqlite3.SQLITE_DENY
        elif control is not None and action in {sqlite3.SQLITE_TRANSACTION, sqlite3.SQLITE_SAVEPOINT}:
            operation = {"BEGIN": "start", "COMMIT": "commit", "ROLLBACK": "rollback"}.get(arg1)
            if action == sqlite3.SQLITE_SAVEPOINT or not control.authorize_owner(
                self, operation or "unknown", decision
            ):
                control.refuse()
                return sqlite3.SQLITE_DENY
        elif control is not None:
            if not control.validate_generation(self) or control.control_violation:
                return sqlite3.SQLITE_DENY
            if action in _SQLITE_WRITE_ACTIONS and decision != sqlite3.SQLITE_DENY and database == "main":
                # A prepared virtual-table write is not an executed FTS5 update.
                control.observe_sqlite_fts_shadow_write(arg1)
        return decision

    def _publication_owner_begin(self, control: PublicationControl) -> None:
        """Start only the pinned, transaction-free private owner checkout."""
        with control.owner_control(self, "start"):
            if self.in_transaction:
                raise PublicationControlError()
            try:
                cursor = sqlite3.Connection.execute(self, "BEGIN IMMEDIATE")
            finally:
                # Native BEGIN may succeed even if its return is interrupted.
                control.owner_began = self.in_transaction
            sqlite3.Cursor.close(cursor)
            if not control.owner_began:
                raise PublicationControlError()

    def _publication_owner_commit(self, control: PublicationControl) -> None:
        """Commit through documented native control, never a public permit."""
        with control.owner_control(self, "commit"):
            try:
                sqlite3.Connection.commit(self)
                if self.in_transaction:
                    raise PublicationControlError()
                control.native_outcome = "committed"
            except BaseException:
                if control.native_outcome == "pending" and not self.in_transaction:
                    control.native_outcome = "unknown"
                raise

    def _publication_owner_fts_checkpoint(self, control: PublicationControl) -> None:
        """Flush FTS5 before settlement without publishing the outer transaction."""
        with control.owner_control(self, "fts_checkpoint"):
            try:
                # Renew cached FTS5 statement decisions under the checkpoint policy.
                self._refresh_publication_authorizer()
                for sql in (f"SAVEPOINT {_SQLITE_FTS_CHECKPOINT_NAME}", f"RELEASE SAVEPOINT {_SQLITE_FTS_CHECKPOINT_NAME}"):
                    cursor = sqlite3.Connection.execute(self, sql)
                    sqlite3.Cursor.close(cursor)
                    if not control.validate_generation(self) or control.control_violation:
                        raise PublicationControlError()
            except BaseException:
                # These fixed operations cannot commit the already open outer transaction.
                with suppress(sqlite3.Error):
                    if not self.in_transaction:
                        control.native_outcome = "rolled_back"
                raise

    def _publication_owner_rollback(self, control: PublicationControl) -> None:
        """Rollback remains private even after unexpected transaction loss."""
        with control.owner_control(self, "rollback"):
            had_transaction = self.in_transaction
            sqlite3.Connection.rollback(self)
            if self.in_transaction:
                raise PublicationControlError()
            if had_transaction:
                control.native_outcome = "rolled_back"
            elif control.native_outcome == "pending":
                control.native_outcome = "unknown"

    def _publication_owner_dispose(self, control: PublicationControl) -> None:
        """Close an unsafe native handle while its admission is still armed."""
        with control.owner_control(self, "dispose"):
            sqlite3.Connection.close(self)

    def _refresh_publication_authorizer(self):
        """Real installation expires prepared authorizer decisions."""
        super().set_authorizer(self._authorizer_dispatch)

    def set_authorizer(self, authorizer_callback):
        """Track caller policy; never replace an active publication callback."""
        self._check_publication_control("authorizer")
        super().set_authorizer(authorizer_callback)
        self._publication_authorizer = authorizer_callback
        self._refresh_publication_authorizer()

    def set_trace_callback(self, trace_callback: Any) -> None:
        """Track native registration; refuse changes to an armed generation."""
        self._check_publication_control("trace_callback")
        super().set_trace_callback(trace_callback)
        self._publication_trace_callback = trace_callback

    def set_progress_handler(self, progress_handler: Any, n: int) -> None:
        """Track enabled native handlers without altering inactive behavior."""
        self._check_publication_control("progress_handler")
        steps = operator.index(n)
        super().set_progress_handler(progress_handler, steps)
        # SQLite disables the handler for a nonpositive instruction interval.
        self._publication_progress_handler = progress_handler if steps > 0 else None

    def create_function(self, *args, **kwargs):
        """Attempted native callback capability is sticky, even on failure."""
        self._check_publication_control("function")
        self._publication_capable = False
        return super().create_function(*args, **kwargs)

    def create_aggregate(self, *args, **kwargs):
        """Mark before native arity conversion or callback registration."""
        self._check_publication_control("aggregate")
        self._publication_capable = False
        return super().create_aggregate(*args, **kwargs)

    def create_window_function(self, *args, **kwargs):
        """Retained window reset remains incompatible with fresh admission."""
        self._check_publication_control("window")
        self._publication_capable = False
        return super().create_window_function(*args, **kwargs)

    def create_collation(self, *args, **kwargs):
        """Refuse active changes without releasing native callback state."""
        self._check_publication_control("collation")
        self._publication_capable = False
        return super().create_collation(*args, **kwargs)

    def setconfig(self, *args, **kwargs):
        """Refuse before native option or boolean conversion and effect."""
        self._check_publication_control("config")
        return super().setconfig(*args, **kwargs)

    def setlimit(self, *args, **kwargs):
        """Preserve native inactive limits; never change an armed connection."""
        self._check_publication_control("limit")
        return super().setlimit(*args, **kwargs)

    def cursor(self, *args, **kwargs):
        """Only the covered cursor factory is an eligible publication path."""
        with self._publication_dispatch():
            factory = args[0] if args else kwargs.get("factory", _PublicationSQLiteCursor)
            if factory is not _PublicationSQLiteCursor:
                self._check_publication_control("cursor_factory")
                self._publication_capable = False
            if not args and "factory" not in kwargs:
                kwargs["factory"] = _PublicationSQLiteCursor
            cursor = sqlite3.Connection.cursor(self, *args, **kwargs)
            if type(cursor) is not _PublicationSQLiteCursor:
                self._publication_capable = False
            return cursor

    def _publication_cursor(self) -> _PublicationSQLiteCursor:
        return sqlite3.Connection.cursor(self, _PublicationSQLiteCursor)

    def execute(self, *args, **kwargs):
        with self._publication_dispatch():
            return self._publication_cursor()._publication_execute(*args, **kwargs)

    def executemany(self, *args, **kwargs):
        with self._publication_dispatch():
            return self._publication_cursor()._publication_executemany(*args, **kwargs)

    def executescript(self, *args, **kwargs):
        self._check_publication_control("script")
        return sqlite3.Cursor.executescript(self._publication_cursor(), *args, **kwargs)

    def commit(self, *args, **kwargs):
        self._check_publication_control("commit")
        return super().commit(*args, **kwargs)

    def rollback(self, *args, **kwargs):
        self._check_publication_control("rollback")
        return super().rollback(*args, **kwargs)

    def close(self):
        pool = self._publication_pool
        if pool is None:
            self._check_publication_control("dispose")
        else:
            # Reserve close before native disposal, which can run finalizers.
            with pool._lock:
                guard_publication_lifecycle(self)
                self._publication_pool = None
        return super().close()

    def __enter__(self):
        self._check_publication_control("context")
        return super().__enter__()

    def __exit__(self, *args):
        self._check_publication_control("context")
        return super().__exit__(*args)

    @property
    def isolation_level(self):
        return super().isolation_level

    @isolation_level.setter
    def isolation_level(self, value):
        self._check_publication_control("mode")
        cast(GetSetDescriptorType, vars(sqlite3.Connection)["isolation_level"]).__set__(self, value)

    @property
    def autocommit(self):
        return super().autocommit

    @autocommit.setter
    def autocommit(self, value):
        self._check_publication_control("mode")
        cast(GetSetDescriptorType, vars(sqlite3.Connection)["autocommit"]).__set__(self, value)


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

    def _check_publication_lifecycle(self) -> None:
        """Preflight every affected checkout while the caller holds the pool lock."""
        for conn in self._connections.values():
            guard_publication_lifecycle(conn)

    def _attach_publication(self, control: Any) -> None:
        """Serialize attachment with shutdown, pruning and factory retirement."""
        with control.backend._pool_lock, self._lock:
            if (
                control.backend._retired
                or self._closed
                or control.connection._publication_pool is not self
                or self._connections.get(threading.get_ident()) is not control.connection
            ):
                raise PublicationControlError() from None
            guard_publication_lifecycle(control.connection, control.state)
            control.pool = self
            control.state.publication_admission = control.connection._publication_control = control

    def _detach_connection(self, connection: sqlite3.Connection) -> None:
        """Detach a matching checkout under the caller's pool lock."""
        for tid, conn in list(self._connections.items()):
            if conn is connection:
                self._connections.pop(tid, None)
                self._thread_refs.pop(tid, None)
        if getattr(self._local, "connection", None) is connection:
            self._local.connection = None

    def _prune_dead_threads(self) -> None:
        """Close connections owned by threads that have exited."""
        with self._lock:
            stale_ids: list[int] = []
            for tid, ref in self._thread_refs.items():
                thread_obj = ref()
                if thread_obj is None or not thread_obj.is_alive():
                    stale_ids.append(tid)
            for tid in stale_ids:
                guard_publication_lifecycle(self._connections.get(tid))
            connections = []
            for tid in stale_ids:
                conn = self._connections.pop(tid, None)
                if conn:
                    connections.append(conn)
                self._thread_refs.pop(tid, None)
        for conn in connections:
            with suppress(OSError, RuntimeError, sqlite3.Error):
                conn.close()

    def get_connection(self) -> sqlite3.Connection:
        """Get a thread-local connection."""
        thread_id = threading.get_ident()
        with self._lock:
            conn = getattr(self._local, "connection", None) or self._connections.get(thread_id)
            control = getattr(conn, "_publication_control", None)
            if control is not None:
                return cast(sqlite3.Connection, control.acquire(conn))
            if self._closed:
                raise DatabaseError("Connection pool is closed")
        self._prune_dead_threads()
        with self._lock:
            conn = getattr(self._local, "connection", None) or self._connections.get(thread_id)
            control = getattr(conn, "_publication_control", None)
            if control is not None:
                return cast(sqlite3.Connection, control.acquire(conn))
            if self._closed:
                raise DatabaseError("Connection pool is closed")
            if not hasattr(self._local, "connection") or self._local.connection is None:
                if thread_id not in self._connections or self._connections[thread_id] is None:
                    conn = self._create_connection()
                    if type(conn) is _PublicationSQLiteConnection:
                        conn._publication_pool = self
                    self._connections[thread_id] = conn
                    self._local.connection = conn
                    self._thread_refs[thread_id] = weakref.ref(threading.current_thread())
                else:
                    self._local.connection = self._connections[thread_id]

            connection: sqlite3.Connection = self._local.connection
            return connection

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
            factory=_PublicationSQLiteConnection,
            check_same_thread=False,
            isolation_level=None,  # Autocommit mode
            uri=self._use_uri,
            # Typeshed only models bool; pass the native sentinel unchanged.
            autocommit=cast(bool, sqlite3.LEGACY_TRANSACTION_CONTROL),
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

            # These built-ins are trusted setup, not caller-installed callbacks.
            sqlite3.Connection.create_function(conn, "h1_sha256", 1, history_sha256, deterministic=True)
            # Built-in SQLite date functions round timestamps to milliseconds.
            sqlite3.Connection.create_function(conn, "tldw_utc_timestamp", 1, utc_iso_sort_key, deterministic=True)
            # SQLite's built-in LOWER handles ASCII only.
            sqlite3.Connection.create_function(
                conn, "tldw_unicode_lower", 1, lambda s: s.lower() if s is not None else None, deterministic=True
            )
            sqlite3.Connection.create_function(conn, "tldw_normalized_text_key", 1, normalized_text_key, deterministic=True)
        except BaseException:
            conn.close()
            raise
        return conn

    def return_connection(self, connection: sqlite3.Connection) -> None:
        """Keep a thread-local checkout cached after checking publication."""
        with self._lock:
            guard_publication_lifecycle(connection)

    def invalidate_connection(self, connection: sqlite3.Connection) -> None:
        """Close a failed handle and remove its matching current-thread cache entry.

        A different current handle remains cached and usable. Matching cached
        handles are detached before close. Ordinary close failures are logged
        by exception type, and the handle cannot be reused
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
        thread_id = threading.get_ident()
        with self._lock:
            guard_publication_lifecycle(connection)
            cached = self._connections.get(thread_id) is connection
            if cached:
                self._detach_connection(connection)
        if cached:
            self._close_rejected_connection(connection, thread_id)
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
            conn = self._connections.get(thread_id)
            guard_publication_lifecycle(conn)
            self._connections.pop(thread_id, None)
            self._thread_refs.pop(thread_id, None)
            self._local.connection = None
        self._close_rejected_connection(conn, thread_id)

    def _close_rejected_connection(self, conn: sqlite3.Connection | None, thread_id: int) -> None:
        """Keep failed-close diagnostics without holding lifecycle locks in native close."""
        if conn is not None:
            try:
                conn.close()
            except Exception as exc:  # noqa: BLE001 - detach after any ordinary close failure
                logger.error(  # noqa: TRY400 - privacy boundary excludes exception details
                    "Failed to close rejected SQLite connection {connection_id} "
                    "on thread {thread_id}; detaching it to prevent reuse (error_type={error_type})",
                    connection_id=id(conn),
                    thread_id=thread_id,
                    error_type=exception_type_for_log(exc),
                )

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
        """Close the pool and the connections no other live thread is using."""
        self._close_connections(self._take_all_connections())

    def _take_all_connections(self) -> list[sqlite3.Connection]:
        """Preflight and detach atomically; return only handles safe to close."""
        current_thread_id = threading.get_ident()
        with self._lock:
            self._check_publication_lifecycle()
            self._closed = True
            connections = []
            for thread_id, conn in self._connections.items():
                if conn is None:
                    continue
                owner_ref = self._thread_refs.get(thread_id)
                owner = owner_ref() if owner_ref is not None else None
                # Closing under another live owner can race an in-flight statement.
                if thread_id != current_thread_id and owner is not None and owner.is_alive():
                    continue
                connections.append(conn)
            self._connections.clear()
            self._thread_refs.clear()
            self._local.connection = None
            return connections

    def _close_connections(self, connections: list[sqlite3.Connection]) -> None:
        """Close detached handles outside lifecycle locks."""
        for conn in connections:
            try:
                conn.close()
            except (OSError, RuntimeError, sqlite3.Error) as exc:
                logger.error(  # noqa: TRY400 - no exception data
                    "SQLite connection close failed (error_type={})", exception_type_for_log(exc)
                )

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
            factory=_PublicationSQLiteConnection,
            check_same_thread=False,
            isolation_level=None,
            uri=use_uri,
            autocommit=cast(bool, sqlite3.LEGACY_TRANSACTION_CONTROL),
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
