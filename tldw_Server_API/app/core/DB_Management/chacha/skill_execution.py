"""Synchronous, existing-only ChaCha ownership for skill execution."""

import sqlite3
import stat
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from os.path import samestat
from pathlib import Path
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management import ChaChaNotes_DB as chacha
from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLConnectionPool
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteConnectionPool
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import (
    attach_prepared_checkout,
    chacha_operation,
    current_connection_state,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths


def _refresh_busy_timeout(conn: sqlite3.Connection, remaining: Callable[[], float] | None) -> None:
    """Bound the next SQLite lock wait; sub-millisecond budgets must not round up."""
    if remaining is not None:
        conn.execute(f"PRAGMA busy_timeout={int(remaining() * 1000)}")


def _verify_sqlite(db: chacha.CharactersRAGDB, remaining: Callable[[], float] | None) -> None:
    """Check the installed schema without running lazy table creation or migrations."""
    conn = db.get_connection()
    try:
        _refresh_busy_timeout(conn, remaining)
        version = conn.execute(
            "SELECT version FROM db_schema_version WHERE schema_name = ?", (db._SCHEMA_NAME,)
        ).fetchone()
        _refresh_busy_timeout(conn, remaining)
        conn.execute(
            "SELECT id, name, description, argument_hint, disable_model_invocation, "
            "user_invocable, allowed_tools, model, context, directory_path, last_modified, "
            "file_hash, uuid, created_at, deleted, version FROM skill_registry LIMIT 0"
        )
    except sqlite3.Error:
        raise chacha.CharactersRAGDBError("Skill registry unavailable.") from None
    if not version or version[0] != db._CURRENT_SCHEMA_VERSION:
        raise chacha.CharactersRAGDBError("Skill registry requires migration.")


def _prepare_postgres(db: chacha.CharactersRAGDB, remaining: Callable[[], float] | None) -> None:
    """Pin a checkout before setting RLS so setup failure also releases it."""
    state = current_connection_state(db)
    backend = db.backend
    pool = backend.get_pool()
    if remaining is None:
        conn = pool.get_connection()
    elif isinstance(pool, PostgreSQLConnectionPool):
        conn = pool.get_connection(timeout=remaining(), bound_operation=True)
    else:
        # A compatible pool must accept the deadline. Never fall back to an unbounded wait.
        checkout: Callable[..., Any] = pool.get_connection
        conn = checkout(timeout=remaining())

    def release() -> None:
        if isinstance(pool, PostgreSQLConnectionPool):
            pool.return_connection(conn, strict=True)
        else:
            pool.return_connection(conn)

    if state is None or not attach_prepared_checkout(db, state, backend, conn, return_pin=release):
        release()
        raise chacha.CharactersRAGDBError("Cannot own skill registry checkout.")
    if remaining is not None:
        remaining()
    # Unlike ordinary best-effort session setup, a failed SET must abort the run.
    with conn.cursor() as cursor:
        cursor.execute(
            "SELECT set_config('app.current_user_id', %s, false) AS owner, "
            "row_security_active('skill_registry') AS enforced",
            (db.client_id,),
        )
        row = cursor.fetchone()
        owner, enforced = (row["owner"], row["enforced"]) if isinstance(row, Mapping) else row
        if owner != db.client_id or enforced is not True:
            raise chacha.CharactersRAGDBError("Skill registry owner isolation unavailable.")
    conn.commit()


@contextmanager
def skill_execution_database(
    user_id: int, db_path: Path, *, remaining: Callable[[], float] | None = None
) -> Iterator[chacha.CharactersRAGDB]:
    """Yield a private wrapper on this worker and fail the operation on release errors."""
    if type(user_id) is not int or user_id <= 0:
        raise ValueError("Invalid skill owner.")
    base = DatabasePaths.resolve_user_db_base_dir()
    expected = base / str(user_id) / DatabasePaths.CHACHA_DB_NAME
    if db_path != expected or expected.resolve() != expected:
        raise ValueError("Invalid owner database target.")

    config = chacha.load_comprehensive_config()
    backend = chacha.get_content_backend(config)
    before = None
    if backend is None:
        try:
            before = expected.stat()
        except OSError:
            raise chacha.CharactersRAGDBError("Existing owner database required.") from None
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or not before.st_size:
            raise chacha.CharactersRAGDBError("Invalid owner database.")
        backend = chacha.SQLiteBackend(
            chacha.DatabaseConfig(backend_type=chacha.BackendType.SQLITE, sqlite_path=f"{expected.as_uri()}?mode=rw")
        )
    elif backend.backend_type != chacha.BackendType.POSTGRESQL:
        raise chacha.CharactersRAGDBError("Unsupported content backend.")

    postgres = backend.backend_type == chacha.BackendType.POSTGRESQL
    with chacha_operation(independent=True) if postgres else nullcontext():
        db = chacha.CharactersRAGDB(
            expected, client_id=str(user_id), backend=backend, require_existing_sqlite=True, _skill_execution=True
        )
        if postgres:
            _prepare_postgres(db, remaining)
            if remaining is not None:
                remaining()
            yield db
            return

        def check_target() -> None:
            try:
                after = expected.lstat()
                if (
                    before is not None
                    and after.st_nlink == 1
                    and samestat(before, after)
                    and expected.resolve() == expected
                ):
                    return
            except OSError:
                raise chacha.CharactersRAGDBError("Owner database changed.") from None
            raise chacha.CharactersRAGDBError("Owner database changed.")

        pool = backend.get_pool()
        if not isinstance(pool, SQLiteConnectionPool):
            raise chacha.CharactersRAGDBError("Unsupported SQLite connection pool.")
        failed = False
        try:
            if remaining is not None:
                remaining()
            db._local.conn = pool.get_connection(nonblocking_setup=remaining is not None)
            _verify_sqlite(db, remaining)
            check_target()
            _refresh_busy_timeout(db.get_connection(), remaining)
            yield db
        except BaseException:
            failed = True
            raise
        finally:
            db._local.conn = None
            try:
                pool.clear_thread_local_connection(strict=True)
            except Exception as exc:  # noqa: BLE001 - preserve an active snapshot error
                if not failed:
                    raise
                logger.warning("SQLite checkout cleanup failed: {}", type(exc).__name__)
        check_target()


@contextmanager
def skill_execution_transaction(
    user_id: int, db_path: Path, *, remaining: Callable[[], float]
) -> Iterator[chacha.CharactersRAGDB]:
    """Recheck the budget after acquiring the write lock and before committing."""
    with skill_execution_database(user_id, db_path, remaining=remaining) as db, db.transaction() as conn:
        budget = remaining()
        if db.backend_type == chacha.BackendType.POSTGRESQL:
            # Zero disables PostgreSQL timeouts. Scope both limits to this
            # transaction so the next pool borrower keeps its normal settings.
            timeout_ms = str(max(1, int(budget * 1000)))
            conn.execute(
                "SELECT set_config('lock_timeout', %s, true), set_config('statement_timeout', %s, true)",
                (timeout_ms, timeout_ms),
            )
            # The verification lock lasts until this outer transaction ends.
            db._ensure_skill_registry_table()
            db._skill_registry_verified = True
        try:
            yield db
        finally:
            db._skill_registry_verified = False
        if db.backend_type == chacha.BackendType.SQLITE:
            _refresh_busy_timeout(db.get_connection(), remaining)
        else:
            remaining()
