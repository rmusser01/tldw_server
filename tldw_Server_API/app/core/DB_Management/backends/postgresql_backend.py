"""
PostgreSQL backend implementation for the database abstraction layer.

This module provides a concrete implementation of the DatabaseBackend
interface for PostgreSQL databases, enabling the application to use
PostgreSQL as an alternative to SQLite.

Note: This implementation requires psycopg (v3) and psycopg-pool, both
core dependencies:
    pip install "psycopg[binary]" psycopg-pool
"""

import contextlib
import os
import re
import time
import weakref
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import contextmanager, suppress
from threading import Lock, RLock
from types import ModuleType
from typing import Any, Optional, Union

from loguru import logger
from sqlglot import Dialect
from sqlglot.errors import TokenError

from tldw_Server_API.app.core.DB_Management.scope_context import get_scope
from tldw_Server_API.app.core.DB_Management.sql_utils import split_sql_statements
from tldw_Server_API.app.core.testing import is_truthy

from .base import (
    AuthorizationDeniedError,
    BackendFeatures,
    BackendType,
    ConnectionPool,
    ConstraintViolationError,
    DatabaseBackend,
    DatabaseConfig,
    DatabaseError,
    FTSQuery,
    LockWaitTimeoutError,
    NoteIdentityUniqueConstraintError,
    QueryResult,
    SavedViewNameUniqueConstraintError,
    TransientContentionError,
    UniqueConstraintError,
)
from .fts_translator import FTSQueryTranslator
from .postgres_fts import postgres_fts_catalog_is_current, postgres_fts_trigger_body
from .publication_control import PublicationControlError, guard_publication_lifecycle
from .query_utils import (
    prepare_backend_many_statement,
    prepare_backend_statement,
)

# Try to import psycopg v3. Keep the legacy flag name for test compatibility.
try:
    import psycopg
    from psycopg.rows import dict_row
    from psycopg.types.numeric import Int4Dumper, IntLoader
    from psycopg.types.string import StrDumper, TextLoader

    try:
        import psycopg_pool as _psycopg_pool
        psycopg_pool: ModuleType | None = _psycopg_pool
    except ImportError:  # core dependency; PostgreSQLConnectionPool refuses to start without it
        psycopg_pool = None
    PSYCOPG2_AVAILABLE = True  # Legacy name used by tests to simulate missing driver
except ImportError:
    PSYCOPG2_AVAILABLE = False
    logger.warning("psycopg (v3) not available. PostgreSQL backend will not work.")

if PSYCOPG2_AVAILABLE:
    _PSYCOPG_DRIVER_EXCEPTIONS: tuple[type[BaseException], ...] = tuple(
        exc
        for exc in (
            getattr(psycopg, "Error", None),
            getattr(psycopg, "Warning", None),
        )
        if isinstance(exc, type) and issubclass(exc, BaseException)
    )
else:
    _PSYCOPG_DRIVER_EXCEPTIONS = ()

# SQLSTATEs a retry of the whole transaction can clear: serialization_failure,
# deadlock_detected, lock_not_available.
_CONTENTION_SQLSTATES = frozenset({"40001", "40P01", "55P03"})

_POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    UnicodeDecodeError,
    DatabaseError,
    *_PSYCOPG_DRIVER_EXCEPTIONS,
)


_WRITE_COMMANDS = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "MERGE",
    "CREATE",
    "ALTER",
    "DROP",
    "TRUNCATE",
    "GRANT",
    "REVOKE",
    "COMMENT",
    "ANALYZE",
    "VACUUM",
    "REFRESH",
    "COPY",
    "CALL",
    "DO",
    "REINDEX",
    "CLUSTER",
}


if PSYCOPG2_AVAILABLE:

    class _PublicationPostgreSQLQuery(psycopg.sql.Composable):
        """Check the command in the driver's own rendering and binding context."""

        def __init__(self, query, check):
            super().__init__(query)
            self._check = check

        def as_bytes(self, context):
            rendered = self._obj.as_bytes(context)
            self._check(rendered)
            return rendered

    class _PublicationPostgreSQLCursor(psycopg.Cursor):
        """Retained native cursors consult the current connection fence."""

        connection: "_PublicationPostgreSQLConnection"

        def execute(self, query, params=None, **kwargs):
            with self.connection._publication_dispatch():
                query, params = self.connection._publication_bindings(self, query, params)
                return psycopg.Cursor.execute(self, query, params, **kwargs)

        def executemany(self, query, params_seq, **kwargs):
            with self.connection._publication_dispatch():
                query, params_seq = self.connection._publication_bindings(self, query, params_seq, many=True)
                if self.connection._publication_control is not None and psycopg.Pipeline.is_supported():
                    # Psycopg 3.1 otherwise enters the forbidden public pipeline.
                    with psycopg.Connection.pipeline(self.connection):
                        return psycopg.Cursor.executemany(self, query, params_seq, **kwargs)
                return psycopg.Cursor.executemany(self, query, params_seq, **kwargs)

        def fetchone(self):
            with self.connection._publication_dispatch():
                return psycopg.Cursor.fetchone(self)

        def fetchmany(self, size=0):
            with self.connection._publication_dispatch():
                return psycopg.Cursor.fetchmany(self, size)

        def fetchall(self):
            with self.connection._publication_dispatch():
                return psycopg.Cursor.fetchall(self)

        def __iter__(self):
            with self.connection._publication_dispatch():
                iterator = psycopg.Cursor.__iter__(self)
            if iterator is self:
                return iterator

            def iterate():
                # Native generators retain a row until advancement or retirement.
                row = None
                try:
                    while True:
                        with self.connection._publication_dispatch():
                            try:
                                row = next(iterator)
                            except StopIteration:
                                return
                        yield row
                finally:
                    with self.connection._publication_dispatch():
                        iterator.close()
                        row = None

            return iterate()

        if hasattr(psycopg.Cursor, "__next__"):

            def __next__(self):
                with self.connection._publication_dispatch():
                    if self.connection._publication_control is None:
                        return psycopg.Cursor.__next__(self)
                    try:
                        return psycopg.Cursor.__next__(self)
                    except StopIteration as exc:
                        if self.rownumber is not None and self.rownumber < self.rowcount:
                            raise
                        exhaustion = exc
                raise exhaustion

        def close(self):
            with self.connection._publication_dispatch():
                return psycopg.Cursor.close(self)

        def nextset(self):
            with self.connection._publication_dispatch():
                return psycopg.Cursor.nextset(self)

        def scroll(self, value, mode="relative"):
            with self.connection._publication_dispatch():
                return psycopg.Cursor.scroll(self, value, mode)

        def stream(self, *args, **kwargs):
            self.connection._check_publication_control()

            def iterate():
                with self.connection._ordinary_operation():
                    self.connection._publication_advanced += 1
                    try:
                        yield from psycopg.Cursor.stream(self, *args, **kwargs)
                    finally:
                        self.connection._publication_advanced -= 1

            return iterate()

        def copy(self, *args, **kwargs):
            # Check deferred contexts again at entry, including retained ones.
            @contextmanager
            def enter():
                with self.connection._ordinary_operation():
                    self.connection._publication_advanced += 1
                    try:
                        with psycopg.Cursor.copy(self, *args, **kwargs) as copy:
                            yield copy
                    finally:
                        self.connection._publication_advanced -= 1

            self.connection._check_publication_control()
            return enter()

        @psycopg.Cursor.row_factory.setter
        def row_factory(self, value):
            with self.connection._ordinary_operation():
                psycopg.Cursor.row_factory.fset(self, value)

    class _PublicationPostgreSQLConnection(psycopg.Connection):
        """Documented native factory subclass with one live admission reference."""

        _publication_pool_ref: Any = None

        @property
        def _publication_pool(self) -> Any:
            """The owning pool, held weakly so an unused pool can still be finalized."""
            ref = self._publication_pool_ref
            return None if ref is None else ref()

        @_publication_pool.setter
        def _publication_pool(self, pool: Any) -> None:
            self._publication_pool_ref = None if pool is None else weakref.ref(pool)

        def __init__(self, *args, **kwargs):
            self._publication_control = None
            self._publication_pool = None
            self._ordinary_dispatches = 0
            self._publication_retiring = False
            self._publication_capable = True
            self._publication_native_contexts = 0
            self._publication_pipelines = 0
            self._publication_advanced = 0
            self._publication_callbacks: dict[str, list[Callable[..., object]]] = {"notice": [], "notify": []}
            super().__init__(*args, **kwargs)
            self.cursor_factory = _PublicationPostgreSQLCursor

        def __setattr__(self, name, value):
            if name in {
                "autocommit",
                "isolation_level",
                "read_only",
                "deferrable",
                "row_factory",
                "cursor_factory",
                "server_cursor_factory",
                "prepare_threshold",
                "prepared_max",
            }:
                with self._ordinary_operation():
                    return super().__setattr__(name, value)
            super().__setattr__(name, value)

        def _check_publication_control(self):
            control = getattr(self, "_publication_control", None)
            if control is not None:
                control.refuse()
                raise PublicationControlError() from None

        def _publication_lexical_mode(self):
            return self.info.parameter_status("standard_conforming_strings") == "on"

        @property
        def in_transaction(self):
            """Native status, not the ChaCha wrapper's legacy constant."""
            return self.info.transaction_status != psycopg.pq.TransactionStatus.IDLE

        @contextmanager
        def _ordinary_operation(self):
            """Exclude attachment until a public control operation finishes."""
            with self._publication_dispatch():
                self._check_publication_control()
                yield

        @contextmanager
        def _publication_dispatch(self):
            # Pair the inactive check with attachment without holding the pool
            # lock across driver I/O, user callbacks or streamed results.
            pool = self._publication_pool
            lock = pool._lock if pool is not None else contextlib.nullcontext()
            with lock:
                control = self._publication_control
                if control is None:
                    self._ordinary_dispatches += 1
            if control is None:
                try:
                    yield
                finally:
                    with lock:
                        self._ordinary_dispatches -= 1
                return
            with control.dispatch_scope(self):
                if not self._publication_lexical_mode():
                    self._check_publication_control()
                try:
                    yield
                except BaseException:
                    control.validate_generation(self)
                    if not self._publication_lexical_mode() or control.control_violation:
                        self._check_publication_control()
                    raise
                else:
                    if (
                        not control.validate_generation(self)
                        or not self._publication_lexical_mode()
                        or control.control_violation
                    ):
                        self._check_publication_control()

        def _publication_bindings(self, cursor, query, params, *, many=False):
            """Classify the whole rendered command; never render data parameters."""
            if self._publication_control is None:
                return query, params
            if isinstance(query, psycopg.sql.Composable):
                query = _PublicationPostgreSQLQuery(query, self._check_publication_statement)
            else:
                self._check_publication_statement(query)

            def snapshot(row):
                owned: dict[str, object] | tuple[object, ...]
                values: Iterable[object]
                if type(row) is dict and all(type(key) is str for key in row):
                    owned = dict(row)
                    values = owned.values()
                elif type(row) in {tuple, list}:
                    owned = tuple(row)
                    values = owned
                else:
                    self._check_publication_control()
                if any(value is not None and type(value) not in {str, bytes, int, float, bool} for value in values):
                    self._check_publication_control()
                return owned

            if many:
                if type(params) not in {tuple, list}:
                    self._check_publication_control()
                params = tuple(snapshot(row) for row in tuple(params))
                if not params and isinstance(query, _PublicationPostgreSQLQuery):
                    # Psycopg never renders an empty batch, but control checks still apply.
                    query = query.as_bytes(psycopg.adapt.Transformer(cursor))
            elif params is not None:
                params = snapshot(params)
            return query, params

        def _check_publication_statement(self, query):
            """Refuse invalid native statements before dispatch."""
            if type(query) is str:
                rendered = query
            elif type(query) is bytes:
                try:
                    rendered = query.decode(self.info.encoding)
                except UnicodeError:
                    self._check_publication_control()
            else:
                self._check_publication_control()
            try:
                dialect = Dialect.get_or_raise("postgres")
                tokens = dialect.tokenize(rendered)
                # SQLGlot COMMAND tails can be opaque: tokenize their source,
                # not their text (which can include quoted semicolons).
                index = 0
                while index + 1 < len(tokens):
                    head, tail = tokens[index : index + 2]
                    if head.token_type.name == "COMMAND" and tail.token_type.name == "STRING":
                        source = rendered[head.end + 1 : tail.end + 1]
                        tokens[index + 1 : index + 2] = dialect.tokenize(source)
                    index += 1
            except (TokenError, UnicodeError, ValueError):
                self._check_publication_control()
            commands = []
            current: list[str] = []
            for token in tokens:
                if token.token_type.name == "SEMICOLON":
                    if current:
                        commands.append(current)
                        current = []
                else:
                    current.append(token.text.upper())
            if current:
                commands.append(current)
            if len(commands) != 1:
                self._check_publication_control()
            words = commands[0]
            # PostgreSQL decodes U&"..." identifiers (including function names)
            # after tokenization. Their spelling cannot be classified here.
            if any(
                first.text.upper() == "U"
                and amp.text == "&"
                and name.token_type.name == "IDENTIFIER"
                and first.end + 1 == amp.start
                and amp.end + 1 == name.start
                for first, amp, name in zip(tokens, tokens[1:], tokens[2:])
            ):
                self._check_publication_control()
            # Only the reviewed dataset selector may change settings through set_config.
            if any(t.text.upper() == "SET_CONFIG" and t.token_type.name != "STRING" for t in tokens) and not re.fullmatch(
                r"\s*SELECT\s+(?:pg_catalog\.)?set_config\(\s*'app\.current_dataset_id'\s*,\s*%s\s*,\s*true\s*\)\s*;?\s*",
                rendered, re.IGNORECASE,
            ):
                self._check_publication_control()
            if words[0] in {
                "BEGIN",
                "START",
                "COMMIT",
                "END",
                "ROLLBACK",
                "ABORT",
                "SAVEPOINT",
                "RELEASE",
                "PREPARE",
                "COPY",
            }:
                self._check_publication_control()
            if words[0] in {"SET", "RESET"}:
                target = 2 if len(words) > 1 and words[1] in {"LOCAL", "SESSION"} else 1
                if len(words) > target and words[target] in {
                    "APP",
                    "APP.CURRENT_USER_ID",
                    "SEARCH_PATH",
                    "SCHEMA",
                    # A $user entry in search_path follows the effective role.
                    "ROLE",
                    "SESSION",
                    "AUTHORIZATION",
                    "SESSION_AUTHORIZATION",
                    "TRANSACTION",
                    "CHARACTERISTICS",
                    "STANDARD_CONFORMING_STRINGS",
                    "ALL",
                    "DEFAULT_TRANSACTION_ISOLATION",
                    "DEFAULT_TRANSACTION_READ_ONLY",
                    "DEFAULT_TRANSACTION_DEFERRABLE",
                }:
                    self._check_publication_control()

        def cursor(self, name="", **kwargs):
            with self._publication_dispatch():
                if self._publication_control is not None and (
                    name or self.cursor_factory is not _PublicationPostgreSQLCursor
                ):
                    self._check_publication_control()
                cursor = psycopg.Connection.cursor(self, name, **kwargs)
                if type(cursor) is not _PublicationPostgreSQLCursor:
                    self._publication_capable = False
                return cursor

        def execute(self, query, params=None, **kwargs):
            with self._publication_dispatch():
                if self._publication_control is None:
                    return psycopg.Connection.execute(self, query, params, **kwargs)
                cursor = psycopg.Connection.cursor(self, binary=kwargs.get("binary", False))
                query, params = self._publication_bindings(cursor, query, params)
                return psycopg.Cursor.execute(cursor, query, params, **kwargs)

        def commit(self):
            with self._ordinary_operation():
                return psycopg.Connection.commit(self)

        def rollback(self):
            with self._ordinary_operation():
                return psycopg.Connection.rollback(self)

        def close(self):
            reserve = getattr(self._publication_pool, "_reserve_lifecycle", None)
            if callable(reserve):
                reserve(self)
            else:
                self._check_publication_control()
            return psycopg.Connection.close(self)

        def _close_legacy_checkout(self) -> bool:
            """Close an abandoned checkout from its own thread without pool bookkeeping."""
            if self._publication_control is not None:
                return False
            psycopg.Connection.close(self)
            return True

        def __enter__(self):
            with self._ordinary_operation():
                return psycopg.Connection.__enter__(self)

        def __exit__(self, *args):
            with self._ordinary_operation():
                return psycopg.Connection.__exit__(self, *args)

        @contextmanager
        def transaction(self, *args, **kwargs):
            with self._ordinary_operation():
                self._publication_native_contexts += 1
                try:
                    with psycopg.Connection.transaction(self, *args, **kwargs) as transaction:
                        yield transaction
                finally:
                    self._publication_native_contexts -= 1

        @contextmanager
        def pipeline(self):
            with self._ordinary_operation():
                self._publication_pipelines += 1
                try:
                    with psycopg.Connection.pipeline(self) as pipeline:
                        yield pipeline
                finally:
                    self._publication_pipelines -= 1

        def set_autocommit(self, value):
            with self._ordinary_operation():
                return psycopg.Connection.set_autocommit(self, value)

        def set_isolation_level(self, value):
            with self._ordinary_operation():
                return psycopg.Connection.set_isolation_level(self, value)

        def set_read_only(self, value):
            with self._ordinary_operation():
                return psycopg.Connection.set_read_only(self, value)

        def set_deferrable(self, value):
            with self._ordinary_operation():
                return psycopg.Connection.set_deferrable(self, value)

        def tpc_begin(self, xid):
            with self._ordinary_operation():
                return psycopg.Connection.tpc_begin(self, xid)

        def tpc_prepare(self):
            with self._ordinary_operation():
                return psycopg.Connection.tpc_prepare(self)

        def tpc_commit(self, xid=None):
            with self._ordinary_operation():
                return psycopg.Connection.tpc_commit(self, xid)

        def tpc_rollback(self, xid=None):
            with self._ordinary_operation():
                return psycopg.Connection.tpc_rollback(self, xid)

        def tpc_recover(self):
            with self._ordinary_operation():
                return psycopg.Connection.tpc_recover(self)

        def add_notice_handler(self, callback):
            with self._ordinary_operation():
                psycopg.Connection.add_notice_handler(self, callback)
                self._publication_callbacks["notice"].append(callback)

        def remove_notice_handler(self, callback):
            with self._ordinary_operation():
                psycopg.Connection.remove_notice_handler(self, callback)
                if callback in self._publication_callbacks["notice"]:
                    self._publication_callbacks["notice"].remove(callback)

        def add_notify_handler(self, callback):
            with self._ordinary_operation():
                psycopg.Connection.add_notify_handler(self, callback)
                self._publication_callbacks["notify"].append(callback)

        def remove_notify_handler(self, callback):
            with self._ordinary_operation():
                psycopg.Connection.remove_notify_handler(self, callback)
                if callback in self._publication_callbacks["notify"]:
                    self._publication_callbacks["notify"].remove(callback)

        def _publication_owner_begin(self, control):
            try:
                with control.owner_control(self, "start"):
                    if self.info.transaction_status != psycopg.pq.TransactionStatus.IDLE or not control.authorize_owner(
                        self, "start"
                    ):
                        raise PublicationControlError()
                    cursor = psycopg.Cursor(self, row_factory=dict_row)
                    try:
                        # Admission can wait for another writer. Later statements must
                        # see its commit even if the session defaults to repeatable read.
                        psycopg.Cursor.execute(cursor, "BEGIN ISOLATION LEVEL READ COMMITTED")
                    finally:
                        control.owner_began = self.info.transaction_status in {
                            psycopg.pq.TransactionStatus.INTRANS,
                            psycopg.pq.TransactionStatus.INERROR,
                        }
                        psycopg.Cursor.close(cursor)
                    if not control.owner_began or control.rollback_only:
                        raise PublicationControlError()
            except psycopg.Error:
                error = DatabaseError("PostgreSQL publication start failed")
            else:
                return
            raise error from None

        def _publication_admission_execute(self, control, query, params=None):
            """Only the fixed admission phase uses a private native cursor."""
            if control.phase != "admitting" or not control._current(self) or control._in_flight:
                raise PublicationControlError()
            control._in_flight = True
            cursor = None
            try:
                cursor = psycopg.Cursor(self, row_factory=dict_row)
                # The fixed private protocol uses int4/text parameters and
                # text/name/char/int8 metadata and void results, never public conversion.
                cursor.adapters.register_dumper(int, Int4Dumper)
                cursor.adapters.register_dumper(str, StrDumper)
                for oid in (25, 19, 18, 2278):
                    cursor.adapters.register_loader(oid, TextLoader)
                cursor.adapters.register_loader(20, IntLoader)
                psycopg.Cursor.execute(cursor, query, params)
                return psycopg.Cursor.fetchall(cursor) if cursor.description else []
            except psycopg.Error as exc:
                lock_wait = exc.sqlstate == "55P03"
            finally:
                if cursor is not None:
                    psycopg.Cursor.close(cursor)
                control._in_flight = False
            if lock_wait:
                raise LockWaitTimeoutError("PostgreSQL lock wait timed out") from None
            raise DatabaseError("PostgreSQL publication admission failed") from None

        def _publication_owner_commit(self, control):
            with control.owner_control(self, "commit"):
                with psycopg.Cursor(self, row_factory=dict_row) as cursor:
                    cursor.adapters.register_loader(25, TextLoader)
                    cursor.execute("SELECT pg_catalog.current_setting('app.current_user_id', true) AS owner")
                    if (cursor.fetchone()["owner"],) != control.owner_client_ids:
                        control.refuse()
                        raise PublicationControlError()
                if not self._publication_lexical_mode() or not control.authorize_owner(self, "commit"):
                    raise PublicationControlError()
                try:
                    psycopg.Connection.commit(self)
                    if self.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
                        raise PublicationControlError()
                    control.native_outcome = "committed"
                except BaseException:
                    if self.info.transaction_status == psycopg.pq.TransactionStatus.IDLE:
                        control.native_outcome = "unknown"
                    raise

        def _publication_owner_rollback(self, control):
            with control.owner_control(self, "rollback"):
                had_transaction = self.info.transaction_status != psycopg.pq.TransactionStatus.IDLE
                psycopg.Connection.rollback(self)
                if self.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
                    raise PublicationControlError()
                if had_transaction:
                    control.native_outcome = "rolled_back"
                elif control.native_outcome == "pending":
                    control.native_outcome = "unknown"

        def _publication_owner_dispose(self, control):
            with control.owner_control(self, "dispose"):
                psycopg.Connection.close(self)


def _reset_pooled_connection(conn: Any) -> None:
    """Scrub per-request session state before a connection returns to the pool.

    The tenant GUCs are written with ``set_config(..., false)``, which is
    session-scoped: it outlives the transaction and rides the connection back
    into the pool. A rollback does not clear it. Without this hook the next
    borrower can inherit the previous request's ``app.current_user_id`` or, worse,
    its ``app.is_admin``, whenever re-applying scope at checkout fails.

    A connection that cannot be fully scrubbed must not be reused, so any
    failure is raised rather than swallowed: return_connection discards a
    connection whose cleanup raises, which is exactly the outcome wanted. Returning
    quietly would put a connection still carrying another account's identity
    back into rotation.
    """
    failures: list[str] = []
    for statement in ("RESET ROLE", "RESET SESSION AUTHORIZATION", "RESET ALL"):
        try:
            with conn.cursor() as cur:
                cur.execute(statement)
        except Exception as exc:  # noqa: BLE001 - recorded, then raised below
            failures.append(f"{statement}: {exc}")

    # psycopg_pool requires check-in to hand back a connection that is NOT
    # in a transaction. The statements above open an implicit one, so it has to
    # be closed here, and with a commit: SET and RESET are transactional in
    # PostgreSQL, so a rollback would undo the very reset just performed.
    try:
        conn.commit()
    except Exception as exc:  # noqa: BLE001 - recorded, then raised below
        failures.append(f"COMMIT: {exc}")
        # Leave no open transaction behind either way; the connection is being
        # discarded, and the rollback cannot make the session state any staler
        # than the failed commit already left it.
        with contextlib.suppress(Exception):
            conn.rollback()

    if failures:
        raise RuntimeError(
            "Could not clear session state from a pooled PostgreSQL connection, "
            "so it may still carry another account's tenant settings. Discarding "
            "it rather than reusing it. Failures: " + "; ".join(failures)
        )


def _close_native_pool(pool: "_psycopg_pool.ConnectionPool[psycopg.Connection[Any]]") -> None:
    """Release the psycopg pool without retaining its wrapper or backend."""
    with suppress(*_POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS):
        pool.close()


class PostgreSQLConnectionPool(ConnectionPool):
    """PostgreSQL connection pool backed by psycopg_pool.

    Every checkout is re-scoped to the current tenant, and a checkout whose
    scope cannot be set is discarded rather than handed out. Check-in runs
    ``_reset_pooled_connection`` so no session state outlives its borrower.
    """

    _apply_scope_settings: Callable[[Any], None]

    def __init__(self, config: DatabaseConfig):
        if not PSYCOPG2_AVAILABLE:
            # Keep message for backward-compatible tests
            raise DatabaseError("psycopg2 is not installed. Install with: pip install psycopg[binary]")
        if psycopg_pool is None:
            raise DatabaseError("psycopg-pool is not installed. Install with: pip install psycopg-pool")

        self.config = config
        self._closed = False
        self._lock = RLock()
        self._connections: list[_PublicationPostgreSQLConnection] = []
        self._dsn = config.postgres_connection_string()
        # Create a psycopg_pool.ConnectionPool with sane production defaults
        max_size, timeout = config.postgres_pool_limits()
        recycle = int(self.config.pool_recycle or 3600)
        self._pool: _psycopg_pool.ConnectionPool[psycopg.Connection[Any]]
        try:
            self._pool = psycopg_pool.ConnectionPool(
                self._dsn,
                connection_class=_PublicationPostgreSQLConnection,
                min_size=1,
                max_size=max_size,
                timeout=timeout,
                max_lifetime=recycle,
                max_idle=recycle,
                open=True,
                # Ensure JSON is parsed into Python objects consistently
                configure=lambda conn: setattr(conn, 'row_factory', dict_row),
            )
        except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS:
            # Session cleanup is owned by return_connection on both paths.
            self._pool = psycopg_pool.ConnectionPool(
                self._dsn, connection_class=_PublicationPostgreSQLConnection, min_size=1, max_size=max_size, timeout=timeout, open=True
            )
        self._close_pool = weakref.finalize(self, _close_native_pool, self._pool)
        pool_class = type(self._pool)
        logger.info(
            "PostgreSQL connection pool active: {}.{}",
            pool_class.__module__,
            pool_class.__qualname__,
        )

    @property
    def closed(self) -> bool:
        """Whether the existing pool has stopped accepting checkouts."""
        return self._closed or self._pool.closed

    def get_connection(self, *, timeout: float | None = None) -> Any:
        with self._lock:
            if self._closed:
                raise DatabaseError("Connection pool is closed")
            for connection in self._connections:
                control = connection._publication_control
                if control is not None and control.execution_is_current():
                    guard_publication_lifecycle(connection)
        if timeout is None:
            conn = self._pool.getconn()
        else:
            try:
                conn = self._pool.getconn(timeout=timeout)
            except _PSYCOPG_DRIVER_EXCEPTIONS:
                raise DatabaseError("PostgreSQL checkout unavailable") from None
        try:
            with self._lock:
                if self._closed:
                    raise DatabaseError("Connection pool is closed")
                if type(conn) is _PublicationPostgreSQLConnection:
                    conn._publication_pool = self
                    conn._publication_retiring = False
                    self._connections.append(conn)
            if hasattr(conn, "row_factory"):
                conn.row_factory = dict_row
            self._apply_scope_settings(conn)
        except BaseException:
            # The checkout may still carry the previous borrower's tenant GUCs.
            self.discard_connection(conn)
            raise
        return conn

    def _reserve_lifecycle(self, connection: Any, state: Any = None) -> None:
        """Exclude attachment before retirement effects, without locking native I/O."""
        with self._lock:
            guard_publication_lifecycle(connection, state)
            if type(connection) is _PublicationPostgreSQLConnection:
                connection._publication_retiring = True

    def return_connection(self, connection: Any) -> None:
        if connection is None:
            return
        self._reserve_lifecycle(connection)
        with self._lock:
            self._connections[:] = [conn for conn in self._connections if conn is not connection]
        if self._closed:
            with suppress(*_POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS):
                connection.close()
            return
        if type(connection) is _PublicationPostgreSQLConnection and not connection._publication_capable:
            # Retained foreign cursors must never meet a later armed checkout.
            self.discard_connection(connection)
            return
        # Queued psycopg reset tasks can be discarded at shutdown; finish the
        # return here so close_all() owns every checked-in connection.
        try:
            connection.rollback()
            _reset_pooled_connection(connection)
        except BaseException as exc:
            self.discard_connection(connection)
            if not isinstance(exc, _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS):
                raise
            logger.bind(exception_type=type(exc).__name__).warning(
                "Discarding PostgreSQL checkout after return cleanup failed"
            )
            return
        try:
            self._pool.putconn(connection)
        except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS:
            with suppress(*_POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS):
                connection.close()

    def invalidate_connection(self, connection: Any) -> None:
        """Discard a failed checkout while preserving pool capacity bookkeeping.

        Delegates to ``discard_connection()``: psycopg receives the closed
        checkout through ``putconn``.

        Args:
            connection: Checkout owned by the caller from this pool, or None
                for a no-op. The caller must not reuse or return it afterward.

        Returns:
            None.

        Raises:
            Exception: Unexpected close or pool errors outside the backend's
                noncritical exception set propagate. Known driver and cleanup
                errors are suppressed by ``discard_connection()``.
        """
        self.discard_connection(connection)

    def discard_connection(self, connection: Any) -> None:
        """Remove a poisoned checkout without making it reusable."""

        if connection is None:
            return
        self._reserve_lifecycle(connection)
        with self._lock:
            self._connections[:] = [conn for conn in self._connections if conn is not connection]
        # psycopg_pool must receive every checkout back for bookkeeping.
        # A closed connection is recognized as broken and replaced.
        try:
            with suppress(*_POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS):
                connection.close()
        finally:
            with suppress(*_POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS):
                self._pool.putconn(connection)

    @contextmanager
    def connection(self, *, timeout: float | None = None) -> Generator[Any, None, None]:
        conn = self.get_connection() if timeout is None else self.get_connection(timeout=timeout)
        try:
            yield conn
        finally:
            self.return_connection(conn)

    def _reserve_shutdown(self) -> None:
        """Refuse active publication before changing any checkout or pool state."""
        with self._lock:
            for connection in self._connections:
                guard_publication_lifecycle(connection)
            for connection in self._connections:
                connection._publication_retiring = True
            self._closed = True
            self._connections.clear()

    def close_all(self) -> None:
        self._reserve_shutdown()
        self._close_pool()

    def get_stats(self) -> dict[str, Any]:
        return {"closed": self._closed, "backend": "postgresql"}

    def _attach_publication(self, admission) -> None:
        """Attach the sole admission under the existing pool bookkeeping lock."""
        with self._lock:
            if self._closed:
                raise DatabaseError("Connection pool is closed")
            guard_publication_lifecycle(admission.connection, admission.state)
            if (
                admission.connection._publication_pool is not self
                or admission.connection._publication_retiring
                or admission.connection._ordinary_dispatches
                or not admission.connection._publication_capable
                or admission.connection.cursor_factory is not _PublicationPostgreSQLCursor
                or admission.connection.autocommit
                or admission.connection.in_transaction
                or any(admission.connection._publication_callbacks.values())
                or not admission.connection._publication_lexical_mode()
                or admission.connection.closed
                or getattr(admission.state, "retiring", False)
            ):
                raise PublicationControlError()
            admission.pool = self
            admission.untracked_checkout = not any(conn is admission.connection for conn in self._connections)
            if admission.untracked_checkout:
                # Direct leases participate in shutdown preflight until admission retires.
                self._connections.append(admission.connection)
            admission.state.publication_admission = admission
            admission.connection._publication_control = admission


class PostgreSQLBackend(DatabaseBackend):
    """PostgreSQL implementation of the database backend."""

    def __init__(self, config: DatabaseConfig):
        super().__init__(config)
        self._pool_lock = Lock()
        self._managed_tx_depths: dict[int, int] = {}
        # Track FTS table names to source tables/columns for Postgres.
        self._fts_table_map: dict[str, dict[str, str]] = {}

    @property
    def backend_type(self) -> BackendType:
        """Get the backend type."""
        return BackendType.POSTGRESQL

    def _get_features(self) -> BackendFeatures:
        """Get PostgreSQL feature support."""
        return BackendFeatures(
            full_text_search=True,   # tsvector/tsquery
            json_support=True,        # JSON/JSONB
            array_support=True,       # Native arrays
            window_functions=True,    # Full support
            cte_support=True,         # WITH queries
            partial_indexes=True,     # Partial indexes
            generated_columns=True,   # GENERATED columns
            upsert_support=True,      # ON CONFLICT
            returning_clause=True,    # RETURNING
            listen_notify=True        # LISTEN/NOTIFY
        )

    # Public API for callers to reapply scope safely
    def apply_scope(self, connection: Optional[Any] = None) -> None:
        """Re-apply the current scope; on failure discard the connection and raise.

        The caller must not reuse or return a connection this raised for.
        """
        if connection is None:
            return
        try:
            self._apply_scope_settings(connection)
        except BaseException:
            if self._pool is not None:
                self._pool.invalidate_connection(connection)
            else:
                with suppress(*_POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS):
                    connection.close()
            raise

    def apply_and_verify_scope(
        self,
        connection: Any,
        *,
        fallback_user_id: str | int | None = None,
    ) -> None:
        """Strictly establish and verify snapshot RLS scope on one connection."""
        try:
            scope = get_scope()
            user_id = fallback_user_id
            org_ids: list[Any] = []
            team_ids: list[Any] = []
            is_admin = False
            session_role: str | None = None
            if scope is not None:
                if scope.user_id is not None:
                    user_id = scope.user_id
                org_ids = list(scope.org_ids or [])
                team_ids = list(scope.team_ids or [])
                is_admin = bool(scope.is_admin)
                session_role = getattr(scope, "session_role", None) or None

            expected = {
                "current_user_id": "" if user_id is None else str(user_id),
                "user_id": "" if user_id is None else str(user_id),
                "org_ids": ",".join(str(value) for value in org_ids),
                "team_ids": ",".join(str(value) for value in team_ids),
                "is_admin": "1" if is_admin else "0",
                "row_security": "on",
            }

            role_switch = os.getenv("TLDW_CONTENT_PG_ROLE_SWITCH", "").strip().lower()
            allowed_roles = {
                role.strip()
                for role in os.getenv("TLDW_CONTENT_PG_ROLE_WHITELIST", "").split(",")
                if role.strip()
            }
            if not (
                session_role
                and role_switch
                and is_truthy(role_switch)
                and (not allowed_roles or session_role in allowed_roles)
            ):
                session_role = None

            with connection.cursor() as cursor:
                if session_role is not None:
                    escaped_role = session_role.replace('"', '""')
                    cursor.execute(f'SET ROLE "{escaped_role}"')
                else:
                    cursor.execute("RESET ROLE")
                    cursor.execute("RESET SESSION AUTHORIZATION")
                cursor.execute("SET row_security = on")
                cursor.execute(
                    "SELECT set_config('app.current_user_id', %s, false)",
                    (expected["current_user_id"],),
                )
                cursor.execute(
                    "SELECT set_config('app.user_id', %s, false)",
                    (expected["user_id"],),
                )
                cursor.execute(
                    "SELECT set_config('app.org_ids', %s, false)",
                    (expected["org_ids"],),
                )
                cursor.execute(
                    "SELECT set_config('app.team_ids', %s, false)",
                    (expected["team_ids"],),
                )
                cursor.execute(
                    "SELECT set_config('app.is_admin', %s, false)",
                    (expected["is_admin"],),
                )

            rows = self.execute(
                "SELECT current_setting('app.current_user_id', true) AS current_user_id, "
                "current_setting('app.user_id', true) AS user_id, "
                "current_setting('app.org_ids', true) AS org_ids, "
                "current_setting('app.team_ids', true) AS team_ids, "
                "current_setting('app.is_admin', true) AS is_admin, "
                "current_setting('row_security', true) AS row_security, "
                "current_role::text AS current_role, session_user::text AS session_user",
                connection=connection,
                log_errors=False,
            ).rows
            if len(rows) != 1:
                raise DatabaseError("PostgreSQL scope verification failed")
            observed = rows[0]
            if any(str(observed.get(key, "")) != value for key, value in expected.items()):
                raise DatabaseError("PostgreSQL scope verification failed")
            expected_role = session_role or str(observed.get("session_user", ""))
            if str(observed.get("current_role", "")) != expected_role:
                raise DatabaseError("PostgreSQL scope verification failed")
            connection.commit()
        except BaseException as exc:  # noqa: BLE001 - preserve non-Exception signals
            if not isinstance(exc, Exception):
                raise
            logger.bind(
                exception_type=type(exc).__name__,
                context="clone_snapshot_scope",
            ).warning("PostgreSQL snapshot scope setup failed")
            raise DatabaseError("PostgreSQL scope verification failed") from None

    @staticmethod
    def _apply_scope_settings(connection: Any) -> None:
        """Apply scope-related GUC settings for row-level security.

        Avoid rolling back active transactions unless necessary; if setting
        parameters fails due to a bad transaction state, rollback and retry once.
        A second failure raises ``DatabaseError``: the connection may still hold
        another account's session GUCs, so the caller must discard it.
        """
        try:
            scope = get_scope()
        except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS:
            scope = None

        user_id = ""
        org_ids = ""
        team_ids = ""
        is_admin = "0"
        session_role: Optional[str] = None

        if scope:
            if scope.user_id is not None:
                try:
                    user_id = str(int(scope.user_id))
                except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS:
                    user_id = str(scope.user_id)
            if scope.org_ids:
                try:
                    org_ids = ",".join(str(int(oid)) for oid in scope.org_ids if oid is not None)
                except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS:
                    org_ids = ",".join(str(oid) for oid in scope.org_ids if oid is not None)
            if scope.team_ids:
                try:
                    team_ids = ",".join(str(int(tid)) for tid in scope.team_ids if tid is not None)
                except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS:
                    team_ids = ",".join(str(tid) for tid in scope.team_ids if tid is not None)
            if scope.is_admin:
                is_admin = "1"
            session_role = getattr(scope, "session_role", None) or None

        # Gate role switching behind explicit configuration and whitelist.
        # Default: disabled; rely on set_config GUCs and row-level security predicates.
        # Role switching must be explicitly enabled via env.
        _role_env = os.getenv("TLDW_CONTENT_PG_ROLE_SWITCH", "").strip().lower()
        allow_role_switch = False if _role_env == "" else is_truthy(_role_env)
        allowed_roles_env = os.getenv("TLDW_CONTENT_PG_ROLE_WHITELIST", "").strip()
        allowed_roles = {r.strip() for r in allowed_roles_env.split(',') if r.strip()}
        if not allow_role_switch or not session_role or (allowed_roles and session_role not in allowed_roles):
            if session_role and (not allow_role_switch or (allowed_roles and session_role not in allowed_roles)):
                logger.debug(f"Session role '{session_role}' not allowed by configuration; skipping role switch")
            session_role = None

        statements = [
            # Maintain both keys for compatibility across modules/tests
            (
                "SELECT set_config('app.current_user_id', %s, false), "
                "set_config('app.user_id', %s, false), "
                "set_config('app.org_ids', %s, false), "
                "set_config('app.team_ids', %s, false), "
                "set_config('app.is_admin', %s, false)",
                (user_id, user_id, org_ids, team_ids, is_admin),
            ),
        ]

        def _run_with_cursor(cur) -> None:
            if session_role:
                escaped_role = session_role.replace('"', '""')
                try:
                    cur.execute(f'SET SESSION AUTHORIZATION "{escaped_role}"')
                except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS:
                    cur.execute(f'SET ROLE "{escaped_role}"')
            else:
                try:
                    cur.execute("RESET SESSION AUTHORIZATION")
                except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS:
                    cur.execute("RESET ROLE")

            with suppress(*_POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS):
                cur.execute("SET row_security = on")

            for sql_stmt, params in statements:
                cur.execute(sql_stmt, params)

        def _apply_once() -> None:
            cursor_factory = getattr(connection, "cursor", None)
            if cursor_factory:
                with cursor_factory() as cur:
                    _run_with_cursor(cur)
            else:
                # Connections without cursors expose the same execute() API.
                _run_with_cursor(connection)

        # First attempt: try to set configs without touching transaction state
        try:
            _apply_once()
        except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS:
            # If we failed (e.g., transaction aborted), rollback and try once more
            try:
                connection.rollback()
            except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS as rollback_exc:
                logger.bind(exception_type=type(rollback_exc).__name__).debug(
                    "Rollback while configuring scope failed"
                )
            try:
                _apply_once()
            except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS as final_exc:
                # Session GUCs outlive transactions, so this connection may still
                # carry the previous borrower's tenant. Callers must discard it.
                logger.bind(exception_type=type(final_exc).__name__).warning(
                    "Failed to configure PostgreSQL session scope settings"
                )
                raise DatabaseError("PostgreSQL session scope could not be applied") from final_exc

    def _tx_depth(self, connection: Any) -> int:
        return self._managed_tx_depths.get(id(connection), 0)

    def _tx_depth_inc(self, connection: Any) -> None:
        key = id(connection)
        self._managed_tx_depths[key] = self._managed_tx_depths.get(key, 0) + 1

    def _tx_depth_dec(self, connection: Any) -> None:
        key = id(connection)
        current = self._managed_tx_depths.get(key, 0)
        if current <= 1:
            self._managed_tx_depths.pop(key, None)
        else:
            self._managed_tx_depths[key] = current - 1

    @staticmethod
    def _strip_leading_comments(sql: str) -> str:
        """Remove leading SQL comments so keyword detection is reliable."""
        text = sql.lstrip()
        while text:
            if text.startswith("--"):
                newline = text.find("\n")
                if newline == -1:
                    return ""
                text = text[newline + 1 :].lstrip()
                continue
            if text.startswith("/*"):
                end = text.find("*/", 2)
                if end == -1:
                    return ""
                text = text[end + 2 :].lstrip()
                continue
            break
        return text

    @staticmethod
    def _split_parenthesized_block(text: str) -> tuple[str, str]:
        """Return the inner content and remainder after a balanced (...) block."""
        if not text.startswith("("):
            return "", text

        depth = 1
        idx = 1
        length = len(text)
        while idx < length and depth > 0:
            ch = text[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    idx += 1
                    break
            elif ch in ("'", '"'):
                quote = ch
                idx += 1
                while idx < length:
                    c = text[idx]
                    if c == quote:
                        if idx + 1 < length and text[idx + 1] == quote:
                            idx += 2
                            continue
                        break
                    idx += 1
            idx += 1

        if depth > 0:
            return "", ""

        body = text[1:idx - 1]
        remainder = text[idx:]
        return body, remainder

    @staticmethod
    def _skip_parenthesized_block(text: str) -> str:
        """Return the substring after the first balanced parenthesized block."""
        _, remainder = PostgreSQLBackend._split_parenthesized_block(text)
        return remainder

    @staticmethod
    def _command_after_cte(sql: str) -> str:
        """Return the first command keyword following an optional CTE block."""
        text = PostgreSQLBackend._strip_leading_comments(sql)
        if not text:
            return ""

        upper = text.upper()
        if not upper.startswith("WITH"):
            return text.split(None, 1)[0].upper()

        # Strip leading WITH (and optional RECURSIVE) keyword.
        text = text[4:].lstrip()
        if text.upper().startswith("RECURSIVE"):
            text = text[len("RECURSIVE"):].lstrip()

        # Skip one or more CTE definitions separated by commas.
        while text:
            # Skip identifier / optional schema qualifier.
            idx = 0
            length = len(text)
            while idx < length and (text[idx].isalnum() or text[idx] in ('_', '.', '"')):
                idx += 1
            original_text = text
            text = PostgreSQLBackend._strip_leading_comments(text[idx:].lstrip())

            # Optional column list e.g., WITH c(id, name) AS ...
            if text.startswith("("):
                _, remainder = PostgreSQLBackend._split_parenthesized_block(text)
                if remainder == "":
                    return ""
                potential_tail = PostgreSQLBackend._strip_leading_comments(remainder.lstrip())
                text = potential_tail if potential_tail.upper().startswith("AS") else original_text

            upper_tail = text.upper()
            if upper_tail.startswith("AS"):
                text = text[2:].lstrip()
                upper_tail = text.upper()
                if upper_tail.startswith("NOT MATERIALIZED"):
                    text = text[len("NOT MATERIALIZED"):].lstrip()
                elif upper_tail.startswith("MATERIALIZED"):
                    text = text[len("MATERIALIZED"):].lstrip()
                text = PostgreSQLBackend._strip_leading_comments(text)

            if not text.startswith("("):
                break

            _, remainder = PostgreSQLBackend._split_parenthesized_block(text)
            if remainder == "":
                return ""
            text = PostgreSQLBackend._strip_leading_comments(remainder.lstrip())
            if text.startswith(","):
                text = text[1:].lstrip()
                continue
            break

        if not text:
            return ""
        text = PostgreSQLBackend._strip_leading_comments(text)
        if not text:
            return ""
        return text.split(None, 1)[0].upper()

    @staticmethod
    def _cte_contains_write(sql: str) -> bool:
        """Check whether any CTE body contains a write command."""
        text = PostgreSQLBackend._strip_leading_comments(sql)
        if not text or not text.upper().startswith("WITH"):
            return False

        text = text[4:].lstrip()
        if text.upper().startswith("RECURSIVE"):
            text = text[len("RECURSIVE"):].lstrip()

        while text:
            idx = 0
            length = len(text)
            while idx < length and (text[idx].isalnum() or text[idx] in ('_', '.', '"')):
                idx += 1
            original_text = text
            text = PostgreSQLBackend._strip_leading_comments(text[idx:].lstrip())

            if text.startswith("("):
                body_candidate, remainder = PostgreSQLBackend._split_parenthesized_block(text)
                if remainder == "":
                    return False
                potential_tail = PostgreSQLBackend._strip_leading_comments(remainder.lstrip())
                text = potential_tail if potential_tail.upper().startswith("AS") else original_text

            upper_tail = text.upper()
            if upper_tail.startswith("AS"):
                text = text[2:].lstrip()
                upper_tail = text.upper()
                if upper_tail.startswith("NOT MATERIALIZED"):
                    text = text[len("NOT MATERIALIZED"):].lstrip()
                elif upper_tail.startswith("MATERIALIZED"):
                    text = text[len("MATERIALIZED"):].lstrip()
                text = PostgreSQLBackend._strip_leading_comments(text)

            if not text.startswith("("):
                break

            body, remainder = PostgreSQLBackend._split_parenthesized_block(text)
            if body == "" and remainder == "":
                return False

            body_head = PostgreSQLBackend._strip_leading_comments(body)
            if body_head:
                command = body_head.split(None, 1)[0].upper()
                if command in _WRITE_COMMANDS:
                    return True

            text = PostgreSQLBackend._strip_leading_comments(remainder.lstrip())
            if text.startswith(","):
                text = text[1:].lstrip()
                continue
            break

        return False

    def _is_write_command(self, command_tag: str, sql: str) -> bool:
        """Determine whether a statement should be treated as a write."""
        normalized = (command_tag or "").upper()
        if not normalized or normalized == "WITH":
            normalized = self._command_after_cte(sql)
        if normalized in _WRITE_COMMANDS:
            return True
        return PostgreSQLBackend._cte_contains_write(sql)

    def connect(self) -> Any:
        """Create a new PostgreSQL connection."""
        if not PSYCOPG2_AVAILABLE:
            # Keep message for compatibility with existing tests
            raise DatabaseError("psycopg2 is not installed")

        dsn = self.config.postgres_connection_string()
        conn = _PublicationPostgreSQLConnection.connect(dsn, row_factory=dict_row)
        if type(conn) is _PublicationPostgreSQLConnection:
            # Bind to the existing authority without starting pool workers for a direct checkout.
            conn._publication_pool = self._pool
        try:
            self._apply_scope_settings(conn)
        except BaseException:
            with suppress(*_POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS):
                conn.close()
            raise
        return conn

    def disconnect(self, connection: Any) -> None:
        """Close a PostgreSQL connection."""
        reserve = getattr(getattr(connection, "_publication_pool", None), "_reserve_lifecycle", None)
        if PSYCOPG2_AVAILABLE and type(connection) is _PublicationPostgreSQLConnection and callable(reserve):
            reserve(connection)
        else:
            guard_publication_lifecycle(connection)
        self._managed_tx_depths.pop(id(connection), None)
        if connection and not connection.closed:
            connection.close()

    @contextmanager
    def transaction(self, connection: Optional[Any] = None) -> Generator[Any, None, None]:
        """PostgreSQL transaction context manager."""
        conn, pool = self._borrow_connection(connection)

        primary_failure: BaseException | None = None
        guard_publication_lifecycle(conn)

        def _rollback() -> None:
            try:
                conn.rollback()
            except BaseException as rollback_exc:  # noqa: BLE001
                logger.bind(exception_type=type(rollback_exc).__name__).warning(
                    "PostgreSQL transaction rollback failed"
                )

        self._tx_depth_inc(conn)
        is_outermost = self._tx_depth(conn) == 1
        try:
            try:
                yield conn
            except BaseException as exc:  # noqa: BLE001
                primary_failure = exc
                if is_outermost:
                    _rollback()
                raise
            if is_outermost:
                try:
                    conn.commit()
                except BaseException as exc:  # noqa: BLE001
                    primary_failure = exc
                    _rollback()
                    if not isinstance(exc, Exception):
                        raise
                    logger.bind(exception_type=type(exc).__name__).error(
                        "PostgreSQL transaction commit failed"
                    )
                    raise DatabaseError(
                        "PostgreSQL transaction commit failed"
                    ) from None
        finally:
            self._tx_depth_dec(conn)
            if pool is not None:
                try:
                    pool.return_connection(conn)
                except BaseException as cleanup_exc:  # noqa: BLE001
                    if primary_failure is not None:
                        logger.bind(
                            exception_type=type(cleanup_exc).__name__
                        ).warning("PostgreSQL transaction connection return failed")
                    elif not isinstance(cleanup_exc, Exception):
                        raise
                    else:
                        logger.bind(
                            exception_type=type(cleanup_exc).__name__
                        ).error("PostgreSQL transaction connection return failed")
                        raise DatabaseError(
                            "PostgreSQL transaction connection return failed"
                        ) from None

    def get_pool(self) -> ConnectionPool:
        """Get or create the connection pool."""
        with self._pool_lock:
            if self._pool is None:
                pool = PostgreSQLConnectionPool(self.config)
                pool._apply_scope_settings = self._apply_scope_settings
                self._pool = pool
            return self._pool

    def _borrow_connection(self, connection: Any | None) -> tuple[Any, ConnectionPool | None]:
        """Keep an internally acquired checkout paired with the pool that issued it."""
        if connection is not None:
            return connection, None
        pool = self.get_pool()
        return pool.get_connection(), pool

    def _prepare_query(
        self,
        query: str,
        params: Optional[Union[tuple, list, dict]]
    ) -> tuple[str, Optional[Union[tuple, dict]]]:
        """Prepare SQL and params for psycopg with robust placeholder handling.

        Delegates to shared query utils to safely convert SQLite-style
        placeholders ('?') to Postgres ('%s'), avoiding replacements inside
        quoted strings. Also normalizes params.
        """
        prepared_sql, prepared_params = prepare_backend_statement(
            BackendType.POSTGRESQL,
            query,
            params,
            apply_default_transform=True,
            ensure_returning=False,
        )
        return prepared_sql, prepared_params

    def execute(
        self,
        query: str,
        params: Optional[Union[tuple, list, dict]] = None,
        connection: Optional[Any] = None,
        *,
        log_errors: bool = True,
    ) -> QueryResult:
        """Execute a query and return results.

        ``log_errors`` remains accepted for backend-interface compatibility;
        driver and rollback details are always redacted.
        """
        start_time = time.time()
        query, params = self._prepare_query(query, params)
        unique_failure = False
        saved_view_name_failure = False
        note_identity_failure = False
        constraint_failure = False
        contention_failure = False
        authorization_failure = False
        conn, pool = self._borrow_connection(connection)

        try:
            cursor = conn.cursor()
            if params:
                cursor.execute(query, params)
            else:
                cursor.execute(query)

            has_description = cursor.description is not None

            # Some wrapped cursors used in higher-level transactions may not expose
            # a psycopg-like `statusmessage` attribute. Guard access to avoid raising
            # during metadata fetches executed within an external transaction.
            statusmsg = getattr(cursor, "statusmessage", None)
            status = (statusmsg or "").split()
            command_tag = status[0].upper() if status else ""
            is_write = self._is_write_command(command_tag, query)

            if has_description:
                rows = cursor.fetchall()
                # psycopg v3 will yield dicts if row_factory is set; otherwise adapt
                if rows and isinstance(rows[0], dict):
                    result_rows = rows  # already dicts
                else:
                    column_names = [col[0] for col in (cursor.description or [])]
                    result_rows = [
                        {column_names[idx]: value for idx, value in enumerate(row)}
                        for row in rows
                    ]
            else:
                result_rows = []

            managed_depth = self._tx_depth(conn)
            if managed_depth == 0 and pool is not None:
                if is_write:
                    conn.commit()
                else:
                    # Close implicit read-only transaction to avoid idle-in-transaction sessions.
                    try:
                        conn.rollback()
                    except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS as rollback_exc:  # noqa: BLE001
                        logger.bind(
                            exception_type=type(rollback_exc).__name__,
                        ).debug("Rollback after read-only execute() failed")

            execution_time = time.time() - start_time

            lastrowid = None
            if result_rows:
                first_row = result_rows[0]
                lastrowid = first_row.get('id') if isinstance(first_row, dict) else None

            return QueryResult(
                rows=result_rows,
                rowcount=cursor.rowcount,
                lastrowid=lastrowid,
                description=cursor.description,
                execution_time=execution_time
            )

        except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS as e:
            _sqlstate = (
                getattr(e, "sqlstate", None)
                if isinstance(e, _PSYCOPG_DRIVER_EXCEPTIONS)
                else None
            )
            unique_failure = _sqlstate == "23505"
            diagnostics = getattr(e, "diag", None)
            constraint_name = getattr(diagnostics, "constraint_name", None)
            saved_view_name_failure = unique_failure and constraint_name == "uq_workspace_source_saved_views_owner_name"
            note_identity_failure = (
                unique_failure and constraint_name == "uq_notes_owner_id"
                and getattr(diagnostics, "table_name", None) == "notes"
            )
            # SQLSTATE class 23 is integrity_constraint_violation: NOT NULL (23502),
            # FOREIGN KEY (23503), UNIQUE (23505), CHECK (23514) and friends. The CLASS
            # of failure only -- the driver exception is still never chained and the
            # message is unchanged.
            constraint_failure = bool(_sqlstate) and str(_sqlstate).startswith("23")
            contention_failure = _sqlstate in _CONTENTION_SQLSTATES
            # 42501 is how a row-level security denial surfaces. Without this the
            # caller cannot tell a tenant boundary from a syntax error, because
            # the driver message is redacted and the cause is not chained.
            authorization_failure = _sqlstate == "42501"
            if pool is not None:
                try:
                    conn.rollback()
                except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS as rollback_exc:  # noqa: BLE001
                    logger.bind(
                        exception_type=type(rollback_exc).__name__,
                    ).debug("Rollback after failed execute() also failed")
            # SQLSTATE is a fixed five-character class code -- it carries no
            # query text, parameters or row values, so it can be logged where
            # the driver message cannot, and it is the difference between
            # "a tenant boundary held" and "the schema is wrong".
            logger.bind(exception_type=type(e).__name__, sqlstate=_sqlstate).error(
                "PostgreSQL query execution failed"
            )
        finally:
            if pool is not None:
                pool.return_connection(conn)

        if note_identity_failure:
            raise NoteIdentityUniqueConstraintError("PostgreSQL query execution failed")
        if saved_view_name_failure:
            raise SavedViewNameUniqueConstraintError("PostgreSQL query execution failed")
        if unique_failure:
            raise UniqueConstraintError("PostgreSQL query execution failed")
        if authorization_failure:
            raise AuthorizationDeniedError(
                "PostgreSQL denied the statement: row-level security policy "
                "or insufficient privilege (SQLSTATE 42501)"
            )
        if constraint_failure:
            raise ConstraintViolationError("PostgreSQL query execution failed")
        if contention_failure:
            error_type = LockWaitTimeoutError if _sqlstate == "55P03" else TransientContentionError
            raise error_type("PostgreSQL query execution failed")
        raise DatabaseError("PostgreSQL query execution failed")

    def execute_many(
        self,
        query: str,
        params_list: Sequence[Union[tuple, list, dict]],
        connection: Optional[Any] = None
    ) -> QueryResult:
        """Execute a query multiple times with different parameters."""
        start_time = time.time()

        conn, pool = self._borrow_connection(connection)

        try:
            cursor = conn.cursor()
            normalized_query, normalized_params = prepare_backend_many_statement(
                BackendType.POSTGRESQL,
                query,
                params_list,
                apply_default_transform=True,
                ensure_returning=False,
            )

            cursor.executemany(normalized_query, normalized_params)

            statusmsg = getattr(cursor, "statusmessage", None)
            status = (statusmsg or "").split()
            command_tag = status[0].upper() if status else ""
            is_write = self._is_write_command(command_tag, normalized_query)

            managed_depth = self._tx_depth(conn)
            if managed_depth == 0 and pool is not None:
                if is_write:
                    conn.commit()
                else:
                    # Close implicit read-only transaction to avoid idle-in-transaction sessions.
                    try:
                        conn.rollback()
                    except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS as rollback_exc:  # noqa: BLE001
                        logger.bind(
                            exception_type=type(rollback_exc).__name__,
                        ).debug("Rollback after read-only execute_many() failed")

            execution_time = time.time() - start_time

            return QueryResult(
                rows=[],
                rowcount=cursor.rowcount,
                lastrowid=None,
                description=cursor.description,
                execution_time=execution_time
            )

        except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS as e:
            if pool is not None:
                try:
                    conn.rollback()
                except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS as rollback_exc:  # noqa: BLE001
                    logger.bind(
                        exception_type=type(rollback_exc).__name__,
                    ).debug("Rollback after failed execute_many() also failed")
            logger.bind(exception_type=type(e).__name__).error(
                "PostgreSQL batch execution failed"
            )
            raise DatabaseError("PostgreSQL batch execution failed") from None
        finally:
            if pool is not None:
                pool.return_connection(conn)

    def create_tables(self, schema: str, connection: Optional[Any] = None) -> None:
        """Create tables from a schema definition."""
        # PostgreSQL doesn't support multiple statements in execute()
        # Split safely to handle dollar-quoted bodies.
        statements = split_sql_statements(schema)

        conn, pool = self._borrow_connection(connection)

        try:
            cursor = conn.cursor()
            for statement in statements:
                if statement:
                    cursor.execute(statement)
            if pool is not None:
                conn.commit()
        except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS as e:
            if pool is not None:
                conn.rollback()
            logger.error(f"Schema creation failed: {e}")
            raise DatabaseError(f"Failed to create schema: {e}") from e
        finally:
            if pool is not None:
                pool.return_connection(conn)

    def table_exists(self, table_name: str, connection: Optional[Any] = None) -> bool:
        """Check if a table exists."""
        query = (
            "SELECT EXISTS ("
            " SELECT FROM information_schema.tables"
            " WHERE table_schema = 'public' AND table_name = %s)"
        )
        result = self.execute(query, (table_name,), connection=connection)
        if result.scalar:
            return True

        folded_name = table_name.lower()
        if folded_name == table_name:
            return False

        # PostgreSQL folds unquoted identifiers to lowercase. Allow mixed-case
        # callers like "MediaFiles" to resolve those tables without losing the
        # ability to distinguish deliberately quoted mixed-case tables.
        folded_result = self.execute(query, (folded_name,), connection=connection)
        return bool(folded_result.scalar)

    def get_table_info(
        self,
        table_name: str,
        connection: Optional[Any] = None
    ) -> list[dict[str, Any]]:
        """Get information about a table's columns."""
        query = """
            SELECT
                column_name as name,
                data_type as type,
                is_nullable = 'YES' as nullable,
                column_default as default,
                false as primary_key
            FROM information_schema.columns
            WHERE table_schema = 'public'
            AND table_name = %s
            ORDER BY ordinal_position
        """
        result = self.execute(query, (table_name,), connection)
        return result.rows

    def create_fts_table(
        self,
        table_name: str,
        source_table: str,
        columns: list[str],
        connection: Optional[Any] = None,
        *,
        rebuild: bool = False,
    ) -> None:
        """Provision or repair a PostgreSQL FTS mapping. An explicit rebuild refreshes every row once."""
        self.features.require("full_text_search")

        conn, pool = self._borrow_connection(connection)

        try:
            ident = self.escape_identifier
            field = f"{table_name}_tsv"
            table = ident(source_table)
            vector = ident(field)
            joined = " || ' ' || ".join(f"coalesce({ident(column)}, '')" for column in columns)
            expected = f"to_tsvector('english', {joined})"
            differs = f"{vector} IS DISTINCT FROM {expected}"
            with conn.cursor() as cursor:
                if rebuild:
                    # Pin the trigger for this refresh while allowing ordinary inserts and updates.
                    cursor.execute(f"LOCK TABLE {table} IN SHARE UPDATE EXCLUSIVE MODE")
                current = postgres_fts_catalog_is_current(self, conn, table_name, source_table, columns)
                if not current:
                    # Serialize concurrent repairs and recheck under the lock before changing the catalog.
                    cursor.execute(f"LOCK TABLE {table} IN ACCESS EXCLUSIVE MODE")
                    current = postgres_fts_catalog_is_current(self, conn, table_name, source_table, columns)
                if not current:
                    cursor.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {vector} tsvector")
                    index = ident(f"idx_{source_table}_{field}")
                    cursor.execute(f"CREATE INDEX IF NOT EXISTS {index} ON {table} USING gin({vector})")
                    function = ident(f"update_{field}_function")
                    trigger = ident(f"update_{field}_trigger")
                    body = postgres_fts_trigger_body(self, field, columns)
                    cursor.execute(
                        psycopg.sql.SQL("CREATE OR REPLACE FUNCTION {}() RETURNS trigger AS {} LANGUAGE plpgsql")
                        .format(psycopg.sql.Identifier(f"update_{field}_function"), psycopg.sql.Literal(body))
                    )
                    cursor.execute(f"DROP TRIGGER IF EXISTS {trigger} ON {table}")
                    cursor.execute(f"CREATE TRIGGER {trigger} BEFORE INSERT OR UPDATE ON {table} "
                                   f"FOR EACH ROW EXECUTE FUNCTION {function}()")
                    if not postgres_fts_catalog_is_current(self, conn, table_name, source_table, columns):
                        raise DatabaseError("PostgreSQL FTS column, index or trigger requires schema-owner repair")

                # Install the new trigger first: the old BEFORE UPDATE trigger would overwrite the new vector.
                if rebuild:
                    # The validated BEFORE UPDATE trigger performs the single materialization.
                    cursor.execute(f"UPDATE {table} SET {vector} = {vector}")  # nosec B608
                elif not current or self.execute(
                    f"SELECT EXISTS(SELECT 1 FROM {table} WHERE {differs})", connection=conn  # nosec B608
                ).scalar:
                    cursor.execute(f"UPDATE {table} SET {vector} = {expected} WHERE {differs}")  # nosec B608

            # Record the mapping for fts_search when table_name != source_table.
            self.register_fts_table(table_name, source_table)

            if pool is not None:
                conn.commit()

        except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS as e:
            if pool is not None:
                conn.rollback()
            logger.error(f"FTS setup failed: {e}")
            raise DatabaseError(f"Failed to create FTS: {e}") from e
        finally:
            if pool is not None:
                pool.return_connection(conn)

    def register_fts_table(self, table_name: str, source_table: str) -> None:
        """Bind an existing FTS alias on this backend without rebuilding its schema."""
        self._fts_table_map[table_name] = {
            "source_table": source_table,
            "fts_column": f"{table_name}_tsv",
        }

    def fts_search(
        self,
        fts_query: FTSQuery,
        connection: Optional[Any] = None
    ) -> QueryResult:
        """Perform a PostgreSQL full-text search."""
        self.features.require("full_text_search")

        if not fts_query.table:
            raise DatabaseError("Table name required for FTS")

        # Build the FTS query
        fts_table = fts_query.table
        fts_column = f"{fts_table}_tsv"
        source_table = fts_table
        mapping = self._fts_table_map.get(fts_table)
        if mapping:
            source_table = mapping.get("source_table", source_table)
            fts_column = mapping.get("fts_column", fts_column)

        normalized_query = FTSQueryTranslator.normalize_query(
            fts_query.query_text,
            "postgresql",
        )
        if not normalized_query:
            raise DatabaseError("FTS query normalized to empty for postgresql")

        query_parts = [
            f"SELECT *, ts_rank({self.escape_identifier(fts_column)}, query) AS rank",
            f"FROM {self.escape_identifier(source_table)},",
            "to_tsquery('english', %s) query",
            f"WHERE {self.escape_identifier(fts_column)} @@ query"
        ]

        params = [normalized_query]

        # Add additional filters
        for key, value in fts_query.filters.items():
            query_parts.append(f"AND {self.escape_identifier(key)} = %s")
            params.append(value)

        # Add ORDER BY
        query_parts.append("ORDER BY rank DESC")

        # Add LIMIT/OFFSET
        if fts_query.limit:
            query_parts.append(f"LIMIT {fts_query.limit}")
        if fts_query.offset:
            query_parts.append(f"OFFSET {fts_query.offset}")

        query = " ".join(query_parts)

        return self.execute(query, tuple(params), connection)

    # --- Optional FTS synonyms support (table + function) ---
    def ensure_synonyms_support(self, connection: Optional[Any] = None) -> None:
        """Create a simple synonyms table and expansion function if not present.

        - Table: fts_synonyms(term TEXT PRIMARY KEY, synonyms TEXT[])
        - Function: synonyms_expand(text) -> text (original + synonyms appended)

        Enables index-time expansion by calling synonyms_expand(title/content)
        before to_tsvector when enabled.
        """
        if not PSYCOPG2_AVAILABLE:
            raise DatabaseError("psycopg not available; cannot ensure synonyms support")
        conn, pool = self._borrow_connection(connection)
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS fts_synonyms (
                    term TEXT PRIMARY KEY,
                    synonyms TEXT[]
                )
                """
            )
            cursor.execute(
                """
                CREATE OR REPLACE FUNCTION synonyms_expand(input TEXT)
                RETURNS TEXT AS $$
                DECLARE
                    arr TEXT[];
                    tok TEXT;
                    out TEXT := '';
                    syns TEXT[];
                BEGIN
                    arr := regexp_split_to_array(coalesce(input,''), '[^[:alnum:]]+');
                    FOREACH tok IN ARRAY arr LOOP
                        IF length(tok) > 0 THEN
                            out := out || tok || ' ';
                            SELECT s.synonyms INTO syns FROM fts_synonyms s WHERE s.term = lower(tok);
                            IF syns IS NOT NULL THEN
                                out := out || array_to_string(syns, ' ') || ' ';
                            END IF;
                        END IF;
                    END LOOP;
                    RETURN trim(out);
                END;
                $$ LANGUAGE plpgsql IMMUTABLE;
                """
            )
            if pool is not None:
                conn.commit()
        except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS as exc:
            try:
                if pool is not None:
                    conn.rollback()
            except _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS:
                pass
            logger.error(f"Failed to ensure FTS synonyms support: {exc}")
            raise DatabaseError(f"Failed to ensure FTS synonyms support: {exc}") from exc
        finally:
            if pool is not None:
                pool.return_connection(conn)

    def update_fts_index(
        self,
        table_name: str,
        connection: Optional[Any] = None
    ) -> None:
        """Update PostgreSQL FTS index (trigger-based, so automatic)."""
        # PostgreSQL FTS is updated automatically via triggers
        # This method exists for API compatibility
        pass

    def escape_identifier(self, identifier: str) -> str:
        """Escape a PostgreSQL identifier."""
        # PostgreSQL uses double quotes for identifiers
        return '"' + identifier.replace('"', '""') + '"'

    def get_last_insert_id(self, connection: Optional[Any] = None) -> Optional[int]:
        """Get the last inserted row ID using RETURNING clause."""
        # PostgreSQL doesn't have a direct equivalent to SQLite's lastrowid
        # Use RETURNING clause in INSERT statements instead
        logger.warning("PostgreSQL doesn't support last_insert_id. Use RETURNING clause in INSERT.")
        return None

    def vacuum(self, connection: Optional[Any] = None) -> None:
        """Vacuum the PostgreSQL database."""
        # VACUUM can't run in a transaction
        if connection:
            conn = connection
            external_conn = True
        else:
            conn = self.connect()  # Need a separate connection
            external_conn = False

        try:
            # Use autocommit for VACUUM
            old_autocommit = getattr(conn, 'autocommit', False)
            with suppress(*_POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS):
                conn.autocommit = True
            cursor = conn.cursor()
            cursor.execute("VACUUM ANALYZE")
            with suppress(*_POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS):
                conn.autocommit = old_autocommit
        finally:
            if not external_conn:
                conn.close()

    def get_database_size(self, connection: Optional[Any] = None) -> int:
        """Get the database size in bytes."""
        query = "SELECT pg_database_size(current_database())"
        result = self.execute(query, connection=connection)
        return result.scalar or 0

    def export_schema(self, connection: Optional[Any] = None) -> str:
        """Export the database schema as SQL."""
        # This would require pg_dump or complex queries
        # Simplified version that gets table definitions
        query = """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public'
            AND table_type = 'BASE TABLE'
        """
        result = self.execute(query, connection=connection)

        schema_parts = []
        for row in result.rows:
            table_name = row['table_name']
            # This is a simplified version - full implementation would need pg_dump
            schema_parts.append(f"-- Table: {table_name}")

        return "\n".join(schema_parts)

    def export_data(
        self,
        table_name: str,
        connection: Optional[Any] = None
    ) -> Generator[dict[str, Any], None, None]:
        """Export data from a table."""
        query = f"SELECT * FROM {self.escape_identifier(table_name)}"  # nosec B608

        conn, pool = self._borrow_connection(connection)

        try:
            cursor = conn.cursor()
            cursor.execute(query)

            for row in cursor:
                yield dict(row)
        finally:
            if pool is not None:
                pool.return_connection(conn)

    def import_data(
        self,
        table_name: str,
        data: list[dict[str, Any]],
        connection: Optional[Any] = None
    ) -> int:
        """Import data into a table."""
        if not data:
            return 0

        # Get column names from first row
        columns = list(data[0].keys())
        columns_str = ", ".join([self.escape_identifier(col) for col in columns])
        placeholders = ", ".join(["%s" for _ in columns])

        query = f"""
            INSERT INTO {self.escape_identifier(table_name)} ({columns_str})
            VALUES ({placeholders})
            ON CONFLICT DO NOTHING
        """  # nosec B608

        # Convert dicts to tuples
        params_list = [tuple(row.get(col) for col in columns) for row in data]

        result = self.execute_many(query, params_list, connection)
        return result.rowcount
