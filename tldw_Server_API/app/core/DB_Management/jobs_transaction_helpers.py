"""Transaction and schema-lock helpers for caller-owned Jobs connections."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, suppress
from time import monotonic, sleep
from typing import Any


def _commit_postgres_transaction(conn: Any, *, operation: str) -> None:
    """Commit a PostgreSQL mutation, rejecting already-aborted transactions."""

    from psycopg.pq import TransactionStatus

    if conn.info.transaction_status == TransactionStatus.INERROR:
        conn.rollback()
        raise RuntimeError(f"Cannot commit PostgreSQL {operation}: transaction is aborted")
    conn.commit()


@contextmanager
def pg_migration_lock(executor: Any, key: str, *, timeout_error: Exception) -> Iterator[None]:
    """Hold a session lock on an autocommit connection without retaining a waiting snapshot."""
    import psycopg

    executor.execute(
        "SELECT MIN(NULLIF(setting,'0')::bigint) FROM pg_settings WHERE name IN ('lock_timeout','statement_timeout')"
    )
    deadline = monotonic() + float(executor.fetchone()[0] or 30_000) / 1000
    # A blocking advisory-lock SELECT retains a snapshot that a partial index
    # builder can wait for. Each autocommit try releases its snapshot instead.
    while True:
        executor.execute(
            "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))",
            (key,),
        )
        if executor.fetchone()[0]:
            break
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise timeout_error
        sleep(min(0.05, remaining))
    try:
        yield
    finally:
        with suppress(psycopg.Error):
            executor.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (key,))
