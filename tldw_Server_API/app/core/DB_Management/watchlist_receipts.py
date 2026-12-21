"""Owner-scoped short-lived receipts for interactive Watchlists writes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from time import time
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase


RECEIPT_DDL = """
    CREATE TABLE IF NOT EXISTS watchlist_operation_receipts (
        user_id TEXT NOT NULL,
        key_hash TEXT NOT NULL,
        request_hash TEXT NOT NULL,
        claim_id TEXT NOT NULL,
        expires_at BIGINT NOT NULL,
        result_json TEXT,
        PRIMARY KEY (user_id, key_hash)
    );
    CREATE INDEX IF NOT EXISTS watchlist_receipts_expiry ON watchlist_operation_receipts(user_id, expires_at);
"""
RECEIPT_RLS_DDL = """
    ALTER TABLE watchlist_operation_receipts ENABLE ROW LEVEL SECURITY;
    ALTER TABLE watchlist_operation_receipts FORCE ROW LEVEL SECURITY;
    DROP POLICY IF EXISTS watchlist_receipt_owner ON watchlist_operation_receipts;
    CREATE POLICY watchlist_receipt_owner ON watchlist_operation_receipts
        USING (user_id = NULLIF(current_setting('app.current_user_id', true), ''))
        WITH CHECK (user_id = NULLIF(current_setting('app.current_user_id', true), ''));
"""
_LIFETIME_SECONDS = 24 * 60 * 60


def _digest(*values: object) -> str:
    """Persist neither the supplied key nor the request body."""
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class OperationClaim:
    """Only the winner receives a token capable of completing this generation."""

    db: WatchlistsDatabase
    key_hash: str
    state: Literal["claimed", "pending", "replay", "conflict"]
    claim_id: str | None = None
    result: dict[str, Any] = field(default_factory=dict)

    def complete(
        self,
        *,
        run_id: int,
        task_id: str | None = None,
        output_id: int | None = None,
        delivery_results: list[dict[str, Any]] | None = None,
    ) -> bool:
        """Save only identifiers and coarse outcomes, never content, addresses or errors."""
        if self.claim_id is None:
            return False
        results = [
            {"channel": row["channel"], "status": row["status"]}
            for row in delivery_results or []
            if row.get("channel") in ("email", "chatbook")
            and row.get("status") in ("sent", "stored", "partial", "failed", "skipped")
        ]
        summary = {"run_id": run_id, "task_id": task_id, "output_id": output_id, "delivery_results": results}
        with scoped_context(user_id=int(self.db.user_id)), self.db.transaction() as conn:
            updated = self.db.backend.execute(
                """UPDATE watchlist_operation_receipts SET result_json = ?
                   WHERE user_id = ? AND key_hash = ? AND claim_id = ? AND result_json IS NULL""",
                (json.dumps(summary), self.db.user_id, self.key_hash, self.claim_id),
                connection=conn,
            )
            return updated.rowcount == 1

    def release(self) -> bool:
        """Delete an uncompleted claim when pre-flight validation rejects before any side effect."""
        if self.claim_id is None:
            return False
        with scoped_context(user_id=int(self.db.user_id)), self.db.transaction() as conn:
            deleted = self.db.backend.execute(
                """DELETE FROM watchlist_operation_receipts
                   WHERE user_id = ? AND key_hash = ? AND claim_id = ? AND result_json IS NULL""",
                (self.db.user_id, self.key_hash, self.claim_id),
                connection=conn,
            )
            return deleted.rowcount == 1


def claim_operation(
    db: WatchlistsDatabase,
    *,
    actor_id: int,
    tenant_id: str,
    key: str,
    action: str,
    resource_id: int,
    payload: dict[str, Any] | None = None,
) -> OperationClaim:
    """Claim after authorization and commit before work. Uncertain attempts remain pending until expiry."""
    key_hash = _digest(tenant_id, actor_id, key)
    request_hash = _digest(action, resource_id, payload)
    token = uuid4().hex
    # Delegated retries use the authorized target's store, including under PostgreSQL RLS.
    with scoped_context(user_id=int(db.user_id)), db.transaction() as conn:
        now = int(time())
        db.backend.execute(
            "DELETE FROM watchlist_operation_receipts WHERE user_id = ? AND expires_at <= ?",
            (db.user_id, now),
            connection=conn,
        )
        inserted = db.backend.execute(
            """INSERT INTO watchlist_operation_receipts (user_id, key_hash, request_hash, claim_id, expires_at)
               VALUES (?, ?, ?, ?, ?) ON CONFLICT (user_id, key_hash) DO NOTHING""",
            (db.user_id, key_hash, request_hash, token, now + _LIFETIME_SECONDS),
            connection=conn,
        )
        if inserted.rowcount == 1:
            return OperationClaim(db, key_hash, "claimed", claim_id=token)
        row = db.backend.execute(
            "SELECT request_hash, result_json FROM watchlist_operation_receipts WHERE user_id = ? AND key_hash = ?",
            (db.user_id, key_hash),
            connection=conn,
        ).first
        if row and row["request_hash"] != request_hash:
            return OperationClaim(db, key_hash, "conflict")
        if not row or row["result_json"] is None:
            return OperationClaim(db, key_hash, "pending")
        return OperationClaim(db, key_hash, "replay", result=json.loads(row["result_json"]))
