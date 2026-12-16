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
import selectors
import time
import weakref
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager, suppress
from threading import Lock
from types import ModuleType
from typing import Any, Optional, Union

from loguru import logger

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
    NoteIdentityUniqueConstraintError,
    QueryResult,
    SavedViewNameUniqueConstraintError,
    TransientContentionError,
    UniqueConstraintError,
)
from .fts_translator import FTSQueryTranslator
from .postgres_fts import postgres_fts_catalog_is_current, postgres_fts_trigger_body
from .query_utils import (
    prepare_backend_many_statement,
    prepare_backend_statement,
)

# Try to import psycopg v3. Keep the legacy flag name for test compatibility.
try:
    import psycopg
    from psycopg.rows import dict_row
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


if PSYCOPG2_AVAILABLE:

    class _PooledConnection(psycopg.Connection):
        """Optionally bound all driver waits from checkout through the final reset."""

        operation_deadline: float | None = None

        def wait(self, gen: Any, *args: Any, **kwargs: Any) -> Any:
            """Bound synchronous protocol I/O without changing ordinary driver waits."""
            deadline = self.operation_deadline
            if deadline is None:
                return super().wait(gen, *args, **kwargs)

            # psycopg 3.1 polls internally without resuming the generator on
            # idle ticks. Its read/write requests use the selectors event mask.
            ready = None
            with selectors.DefaultSelector() as selector:
                while time.monotonic() < deadline:
                    try:
                        waiting = gen.send(ready)
                    except StopIteration as done:
                        return done.value
                    fd = self.fileno()
                    selector.register(fd, waiting)
                    events = selector.select(max(0.0, deadline - time.monotonic()))
                    if not events:
                        break
                    selector.unregister(fd)
                    ready = events[0][1]
            # An interrupted exchange is not safe to reset or lend again.
            self.close()
            raise TimeoutError("PostgreSQL operation deadline exceeded")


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
        self._dsn = config.postgres_connection_string()
        # Create a psycopg_pool.ConnectionPool with sane production defaults
        max_size, timeout = config.postgres_pool_limits()
        recycle = int(self.config.pool_recycle or 3600)
        self._pool: _psycopg_pool.ConnectionPool[psycopg.Connection[Any]]
        try:
            self._pool = psycopg_pool.ConnectionPool(
                self._dsn,
                connection_class=_PooledConnection,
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
                self._dsn, connection_class=_PooledConnection, min_size=1, max_size=max_size, timeout=timeout, open=True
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

    def get_connection(self, *, timeout: float | None = None, bound_operation: bool = False) -> Any:
        if self._closed:
            raise DatabaseError("Connection pool is closed")
        deadline = time.monotonic() + timeout if bound_operation and timeout is not None else None
        if timeout is None:
            conn = self._pool.getconn()
        else:
            try:
                conn = self._pool.getconn(timeout=timeout)
            except _PSYCOPG_DRIVER_EXCEPTIONS:
                raise DatabaseError("PostgreSQL checkout unavailable") from None
        if hasattr(conn, 'row_factory'):
            conn.row_factory = dict_row
        try:
            if deadline is not None:
                conn.operation_deadline = deadline
            self._apply_scope_settings(conn)
        except BaseException:
            # The checkout may still carry the previous borrower's tenant GUCs.
            self.discard_connection(conn)
            raise
        return conn

    def return_connection(self, connection: Any, *, strict: bool = False) -> None:
        """Return a checkout, optionally surfacing reset and check-in failures."""
        if self._closed or connection is None:
            if strict and connection is not None:
                connection.close()
                return
            with suppress(*_POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS):
                connection.close()
            return
        # Queued psycopg reset tasks can be discarded at shutdown; finish the
        # return here so close_all() owns every checked-in connection.
        try:
            connection.rollback()
            _reset_pooled_connection(connection)
            if isinstance(connection, _PooledConnection):
                connection.operation_deadline = None
        except BaseException as exc:
            self.discard_connection(connection)
            if strict or not isinstance(exc, _POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS):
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
            if strict:
                raise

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

    def close_all(self) -> None:
        self._close_pool()

    def get_stats(self) -> dict[str, Any]:
        return {"closed": self._closed, "backend": "postgresql"}

    @property
    def _closed(self) -> bool:
        """Whether shutdown has claimed the one-shot native pool closer."""
        return not self._close_pool.alive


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
        conn = psycopg.connect(dsn, row_factory=dict_row)
        try:
            self._apply_scope_settings(conn)
        except BaseException:
            with suppress(*_POSTGRES_BACKEND_NONCRITICAL_EXCEPTIONS):
                conn.close()
            raise
        return conn

    def disconnect(self, connection: Any) -> None:
        """Close a PostgreSQL connection."""
        self._managed_tx_depths.pop(id(connection), None)
        if connection and not connection.closed:
            connection.close()

    @contextmanager
    def transaction(self, connection: Optional[Any] = None) -> Generator[Any, None, None]:
        """PostgreSQL transaction context manager."""
        conn, pool = self._borrow_connection(connection)

        primary_failure: BaseException | None = None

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
            raise TransientContentionError("PostgreSQL query execution failed")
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
