"""Row-level coordination for sandbox workers and cancellation requests."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any


@contextmanager
def locked_run(connection: Any, run_id: str) -> Iterator[dict[str, Any] | None]:
    """Check the current owner and clock under the same lock as the caller's write."""
    sqlite = isinstance(connection, sqlite3.Connection)
    with nullcontext() if sqlite else connection.transaction():
        if sqlite:
            connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT phase, claim_owner, claim_expires_at, message, backend_owner FROM sandbox_runs WHERE id=?"
            if sqlite
            else "SELECT phase, claim_owner, claim_expires_at, message, backend_owner FROM sandbox_runs WHERE id=%s FOR UPDATE",
            (run_id,),
        ).fetchone()
        yield dict(row) if row else None


def request_cancellation(connection: Any, run_id: str) -> bool:
    """Signal the executing worker without copying stale fields or freeing capacity."""
    sql = "UPDATE sandbox_runs SET message='cancellation_requested' WHERE id=? AND phase IN ('starting','running')"
    if not isinstance(connection, sqlite3.Connection):
        sql = sql.replace("?", "%s")
    return bool(connection.execute(sql, (run_id,)).rowcount == 1)
