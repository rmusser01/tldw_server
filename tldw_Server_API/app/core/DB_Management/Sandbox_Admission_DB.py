"""Transaction-scoped SQL for creating Sandbox runs and sessions."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any


@contextmanager
def admission_transaction(connection: Any) -> Iterator[SandboxAdmissionDB]:
    """Serialize the replay lookup and global capacity decision until commit."""
    if isinstance(connection, sqlite3.Connection):
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            yield SandboxAdmissionDB(connection, sqlite=True)
    else:
        # PostgresStore connections are autocommit outside this transaction.
        with connection.transaction():
            # A waiter must see the winner's commits after acquiring the lock.
            connection.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
            connection.execute("SELECT pg_advisory_xact_lock(hashtext('sandbox_queue_admission'))")
            yield SandboxAdmissionDB(connection, sqlite=False)


class SandboxAdmissionDB:
    """Operate on a single locked transaction. All new rows are insert-only."""

    def __init__(self, connection: Any, *, sqlite: bool) -> None:
        self.connection = connection
        self.sqlite = sqlite

    def _execute(self, statement: str, params: tuple[Any, ...]) -> Any:
        """Translate only the bind markers of this module's static statements."""
        if not self.sqlite:
            statement = statement.replace("?", "%s")
        return self.connection.execute(statement, params)

    def _insert(self, statement: str, params: tuple[Any, ...]) -> None:
        """A trigger can suppress a write without raising a database exception."""
        if self._execute(statement, params).rowcount != 1:
            raise RuntimeError("missing admission write")

    def lookup(self, endpoint: str, owner: str, key: str, cutoff: float) -> Any:
        """Expire old mappings, then read the winner for this scope if present."""
        self._execute("DELETE FROM sandbox_idempotency WHERE created_at < ?", (cutoff,))
        return self._execute(
            "SELECT fingerprint, object_id, created_at FROM sandbox_idempotency "
            "WHERE endpoint=? AND user_key=? AND key=?",
            (endpoint, owner, key),
        ).fetchone()

    def record(
        self, endpoint: str, owner: str, key: str, fingerprint: str, response: dict[str, Any], now: float
    ) -> None:
        """Fail the entire admission if the response cannot be recorded."""
        self._insert(
            "INSERT INTO sandbox_idempotency "
            "(endpoint,user_key,key,fingerprint,object_id,response_body,created_at) VALUES (?,?,?,?,?,?,?)",
            (endpoint, owner, key, fingerprint, response["id"], json.dumps(response, ensure_ascii=False), now),
        )

    def expire_queued(self, now: float, ttl: int) -> list[tuple[str, str | None]]:
        """Expire only waiting rows with no live claim, including other nodes' rows."""
        cutoff = datetime.fromtimestamp(now - ttl, timezone.utc)
        timestamp = datetime.fromtimestamp(now, timezone.utc)
        if self.sqlite:
            rows = self._execute(
                "UPDATE sandbox_runs SET phase='failed', message='queue_ttl_expired', "
                "finished_at=?, claim_owner=NULL, claim_expires_at=NULL WHERE phase='queued' "
                "AND (claim_owner IS NULL OR claim_expires_at IS NULL OR julianday(claim_expires_at) <= julianday(?)) "
                "AND id IN (SELECT run_id FROM run_queue WHERE julianday(enqueued_at) < julianday(?)) "
                "RETURNING id, runtime",
                (timestamp.replace(tzinfo=None).isoformat(), timestamp.isoformat(), cutoff.isoformat()),
            ).fetchall()
        else:
            # Lock run_queue before sandbox_runs, matching PostgresRunQueueDB.dequeue and .expire.
            rows = self._execute(
                "WITH candidates AS ("
                "  SELECT run_id FROM run_queue WHERE enqueued_at < ? FOR UPDATE SKIP LOCKED"
                ") "
                "UPDATE sandbox_runs SET phase='failed', message='queue_ttl_expired', "
                "finished_at=?, claim_owner=NULL, claim_expires_at=NULL WHERE phase='queued' "
                "AND (claim_owner IS NULL OR claim_expires_at IS NULL OR claim_expires_at::timestamptz <= ?) "
                "AND id IN (SELECT run_id FROM candidates) RETURNING id, runtime",
                (cutoff, timestamp.replace(tzinfo=None).isoformat(), timestamp),
            ).fetchall()
        for row in rows:
            self._execute("DELETE FROM run_queue WHERE run_id=?", (row["id"],))
        return [(row["id"], row["runtime"]) for row in rows]

    def counts(self, owner: str, response: dict[str, Any]) -> dict[str, int]:
        """Count all queued runs even when a worker has taken their queue row."""
        row = self._execute(
            "SELECT COUNT(*) AS total, COUNT(CASE WHEN user_id=? THEN 1 END) AS user_id, "
            "COUNT(CASE WHEN persona_id=? THEN 1 END) AS persona_id, "
            "COUNT(CASE WHEN workspace_id=? THEN 1 END) AS workspace_id, "
            "COUNT(CASE WHEN workspace_group_id=? THEN 1 END) AS workspace_group_id "
            "FROM sandbox_runs WHERE phase='queued'",
            (owner, response["persona_id"], response["workspace_id"], response["workspace_group_id"]),
        ).fetchone()
        return dict(row)

    def insert_run(self, owner: str, response: dict[str, Any], now: float) -> None:
        """Insert a new queued status and its dispatch entry."""
        self._insert(
            "INSERT INTO sandbox_runs (id,user_id,spec_version,runtime,base_image,session_id,"
            "persona_id,workspace_id,workspace_group_id,scope_snapshot_id,phase,policy_hash) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                response["id"],
                owner,
                response["spec_version"],
                response["runtime"],
                response["base_image"],
                response["session_id"],
                response["persona_id"],
                response["workspace_id"],
                response["workspace_group_id"],
                response["scope_snapshot_id"],
                response["phase"],
                response["policy_hash"],
            ),
        )
        timestamp = datetime.fromtimestamp(now, timezone.utc)
        self._insert(
            "INSERT INTO run_queue (run_id,user_id,priority,enqueued_at) VALUES (?,?,0,?)",
            (response["id"], owner, timestamp.isoformat(sep=" ") if self.sqlite else timestamp),
        )

    def insert_session(self, owner: str, response: dict[str, Any], path: str | None, now: float) -> None:
        """Store the session using the same fields as its replay response."""
        self._insert(
            "INSERT INTO sandbox_sessions "
            "(id,user_id,runtime,base_image,cpu_limit,memory_mb,timeout_sec,network_policy,env,labels,"
            "trust_level,persona_id,workspace_id,workspace_group_id,scope_snapshot_id,expires_at,"
            "workspace_path,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                response["id"],
                owner,
                response["runtime"],
                response["base_image"],
                response["cpu_limit"],
                response["memory_mb"],
                response["timeout_sec"],
                response["network_policy"],
                json.dumps(response["env"]),
                json.dumps(response["labels"]),
                response["trust_level"],
                response["persona_id"],
                response["workspace_id"],
                response["workspace_group_id"],
                response["scope_snapshot_id"],
                response["expires_at"],
                path,
                now,
                now,
            ),
        )
