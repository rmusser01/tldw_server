"""Durable, leased handoff for the core Evaluations runner (ADR-135)."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from loguru import logger

from .backends.base import BackendType

if TYPE_CHECKING:
    from .Evaluations_DB import EvaluationsDatabase

LEASE_SECONDS = 120
CREDENTIAL_HANDOFF_SECONDS = 30
DISPATCH_DDL = """
CREATE TABLE IF NOT EXISTS evaluation_run_dispatch (
    run_id TEXT PRIMARY KEY REFERENCES evaluation_runs(id) ON DELETE CASCADE,
    owner TEXT NOT NULL,
    request TEXT NOT NULL,
    token TEXT,
    provenance TEXT,
    available_at DOUBLE PRECISION NOT NULL DEFAULT 0,
    started BOOLEAN NOT NULL DEFAULT FALSE,
    delivered BOOLEAN NOT NULL DEFAULT FALSE,
    notified BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS idx_evaluation_dispatch_due ON evaluation_run_dispatch(available_at, run_id);
CREATE TABLE IF NOT EXISTS evaluation_run_items (
    run_id TEXT NOT NULL REFERENCES evaluation_run_dispatch(run_id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    result TEXT NOT NULL,
    PRIMARY KEY (run_id, position)
);
"""
POSTGRES_DISPATCH_DDL = DISPATCH_DDL.replace("request TEXT", "request JSONB").replace("result TEXT", "result JSONB")
# Bind the lease to the executing task only. An API cancellation is an independent writer.
active_claim: ContextVar[tuple[str, str] | None] = ContextVar("active_evaluation_claim", default=None)


def enqueue(cursor: Any, run_id: str, owner: str, request: dict[str, Any]) -> None:
    """Store only execution inputs absent from the run row, never runtime credentials."""
    # A scanner cannot supply request-only credentials. Give the original task first refusal.
    needs_credentials = request.get("own_key") or request.get("request_key")
    available_at = time.time() + (CREDENTIAL_HANDOFF_SECONDS if needs_credentials else 0)
    cursor.execute(
        """INSERT INTO evaluation_run_dispatch (run_id, owner, request, available_at) VALUES (?, ?, ?, ?)
           ON CONFLICT (run_id) DO NOTHING""",
        (run_id, owner, json.dumps(request), available_at),
    )


def fence(cursor: Any, run_id: str) -> bool:
    """Lock and renew this attempt before changing progress, usage or the outcome."""
    claim = active_claim.get()
    if claim is None or claim[0] != run_id:
        return True
    now = time.time()
    cursor.execute(
        """UPDATE evaluation_run_dispatch SET available_at = ?
           WHERE run_id = ? AND token = ? AND available_at > ?""",
        (now + LEASE_SECONDS, run_id, claim[1], now),
    )
    return bool(cursor.rowcount)


class RunDispatch:
    """Serialize claims, checkpoint writes and retirement with the Evaluations backend."""

    def __init__(self, db: EvaluationsDatabase):
        self.db = db

    @contextmanager
    def transaction(self) -> Iterator[Any]:
        with self.db.get_connection() as conn:
            if self.db.backend_type == BackendType.SQLITE:
                with conn:
                    yield conn
            else:
                backend = self.db.backend
                if backend is None:
                    raise RuntimeError("Evaluations backend unavailable")
                with backend.transaction(conn._conn):
                    yield conn

    def due(self) -> list[str]:
        """Bound concurrent discovery, allowing competing API replicas to share recovery."""
        with self.transaction() as conn:
            rows = conn.execute(
                """SELECT run_id FROM evaluation_run_dispatch WHERE available_at <= ?
                   ORDER BY available_at, run_id LIMIT 32""",
                (time.time(),),
            ).fetchall()
            return [row["run_id"] for row in rows]

    def claim(self, run_id: str, *, initial: bool = False) -> dict[str, Any] | None:
        now = time.time()
        token = uuid4().hex
        with self.transaction() as conn:
            row = conn.execute(
                """UPDATE evaluation_run_dispatch SET token = ?, available_at = ?
                   WHERE run_id = ? AND (available_at <= ? OR (? AND token IS NULL)) RETURNING *""",
                (token, now + LEASE_SECONDS, run_id, now, initial),
            ).fetchone()
            if not row:
                return None
            run = conn.execute("SELECT * FROM evaluation_runs WHERE id = ?", (run_id,)).fetchone()
            return {
                **dict(row),
                "request": self.db._json_maybe(row["request"], default={}),
                "run": self.db._row_to_run_dict(run),
                "webhook_url": run["webhook_url"],
            }

    def renew(self, run_id: str, token: str) -> bool:
        # A remote cancellation stops execution. Keep the lease while delivering
        # terminal callbacks, including a cancellation event already reserved.
        now = time.time()
        with self.transaction() as conn:
            return bool(
                conn.execute(
                    """UPDATE evaluation_run_dispatch SET available_at = ?
                   WHERE run_id = ? AND token = ? AND available_at > ?
                     AND (notified OR EXISTS (SELECT 1 FROM evaluation_runs WHERE id = ? AND status <> 'cancelled'))""",
                    (now + LEASE_SECONDS, run_id, token, now, run_id),
                ).rowcount
            )

    def release(self, run_id: str, token: str, *, finished: bool) -> None:
        """Delete scratch results only after the outcome and delivery have settled."""
        with self.transaction() as conn:
            now = time.time()
            if finished:
                # The lease can expire between the callback and subscriber handoffs.
                # Leave unmarked events for the next claimant in that case.
                conn.execute(
                    "DELETE FROM evaluation_run_dispatch WHERE run_id = ? AND token = ? AND available_at > ?",
                    (run_id, token, now),
                )
            else:
                # Remain immediately eligible, behind work already waiting for a scan.
                conn.execute(
                    """UPDATE evaluation_run_dispatch SET token = NULL, available_at = ?
                       WHERE run_id = ? AND token = ? AND available_at > ?""",
                    (now, run_id, token, now),
                )

    def mark(self, run_id: str, token: str, stage: str) -> bool:
        """Reserve each notification once, independently of execution retries."""
        sql = {
            "started": """UPDATE evaluation_run_dispatch SET started = TRUE
                          WHERE run_id = ? AND token = ? AND available_at > ? AND NOT started""",
            "delivered": """UPDATE evaluation_run_dispatch SET delivered = TRUE
                            WHERE run_id = ? AND token = ? AND available_at > ? AND NOT delivered""",
            "notified": """UPDATE evaluation_run_dispatch SET notified = TRUE
                           WHERE run_id = ? AND token = ? AND available_at > ? AND NOT notified""",
        }[stage]
        with self.transaction() as conn:
            return bool(conn.execute(sql, (run_id, token, time.time())).rowcount)

    def pin_inputs(self, run_id: str, provenance: dict[str, Any]) -> bool:
        """Refuse to combine checkpoints from different definitions or datasets."""
        snapshot = json.dumps(provenance, sort_keys=True)
        with self.transaction() as conn:
            if not fence(conn.cursor(), run_id):
                return False
            if not conn.execute(
                """UPDATE evaluation_run_dispatch SET provenance = ?
                   WHERE run_id = ? AND (provenance IS NULL OR provenance = ?)""",
                (snapshot, run_id, snapshot),
            ).rowcount:
                raise ValueError("Evaluation inputs changed during recovery")
            return True

    def save_item(self, run_id: str, index: int, result: dict[str, Any]) -> bool:
        with self.transaction() as conn:
            if not fence(conn.cursor(), run_id):
                return False
            conn.execute(
                """INSERT INTO evaluation_run_items (run_id, position, result) VALUES (?, ?, ?)
                   ON CONFLICT (run_id, position) DO NOTHING""",
                (run_id, index, json.dumps(result)),
            )
            return True

    def items(self, run_id: str) -> dict[int, dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT position, result FROM evaluation_run_items WHERE run_id = ?", (run_id,)
            ).fetchall()
            return {row["position"]: self.db._json_maybe(row["result"], default={}) for row in rows}


def pending_sqlite_files() -> Iterator[Path]:
    """Probe canonical files read-only. Do not bootstrap databases for inactive users."""
    from .db_path_utils import DatabasePaths

    root = DatabasePaths.resolve_user_db_base_dir()
    if not root.is_dir():
        return
    for folder in root.iterdir():
        if not folder.is_dir() or folder.is_symlink():
            continue
        try:
            path = DatabasePaths.resolve_evaluations_db_path(folder.name)
            if not path.is_file() or path.parent.parent != folder:
                continue
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)) as conn:
                if not conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'evaluation_run_dispatch'"
                ).fetchone():
                    continue
                pending = conn.execute(
                    "SELECT 1 FROM evaluation_run_dispatch WHERE available_at <= ? LIMIT 1", (time.time(),)
                ).fetchone()
            if pending:
                yield path
        except (OSError, ValueError, sqlite3.Error):
            logger.warning("Could not probe one Evaluations database for pending work")
