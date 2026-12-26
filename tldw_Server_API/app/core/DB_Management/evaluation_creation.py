"""Atomic create receipts for the three core Evaluations resources."""

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from .backends.base import BackendType
from .evaluation_dispatch import enqueue

if TYPE_CHECKING:
    from .Evaluations_DB import EvaluationsDatabase


CREATE_RECEIPTS_DDL = """
CREATE TABLE IF NOT EXISTS evaluation_create_receipts (
    user_id TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    request_digest TEXT NOT NULL,
    dispatch_pending BOOLEAN NOT NULL DEFAULT FALSE,
    PRIMARY KEY (user_id, entity_type, idempotency_key),
    FOREIGN KEY (user_id, entity_type, idempotency_key)
        REFERENCES idempotency_keys(user_id, entity_type, idempotency_key) ON DELETE CASCADE
)
"""


RECEIPT_RLS_DDL = """
ALTER TABLE evaluation_create_receipts ENABLE ROW LEVEL SECURITY;
ALTER TABLE evaluation_create_receipts FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS evaluation_create_receipt_owner ON evaluation_create_receipts;
CREATE POLICY evaluation_create_receipt_owner ON evaluation_create_receipts
    USING (user_id = NULLIF(current_setting('app.current_user_id', true), ''))
    WITH CHECK (user_id = NULLIF(current_setting('app.current_user_id', true), ''));
"""


class CreateConflict(ValueError):
    """A retained key cannot safely replay the requested resource."""


def _digest(value: Any) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Creation:
    row: dict[str, Any]
    replay: bool
    dispatch_pending: bool


class EvaluationCreateRepository:
    """Bind all receipt, ownership and row checks to the same database and transaction."""

    def __init__(self, db: "EvaluationsDatabase", owner: str, entity: str, key: str, payload: dict[str, Any]) -> None:
        self.db = db
        self.owner = owner
        self.entity = entity
        self.scope = (owner, entity, key)
        self.payload = payload
        self.dispatch_request: dict[str, Any] | None = None
        self.digest = _digest(payload)

    @contextmanager
    def transaction(self, *, write: bool = True) -> Iterator[Any]:
        with self.db.get_connection() as conn:
            if self.db.backend_type == BackendType.SQLITE:
                with conn:
                    conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                    yield conn
            else:
                if self.db.backend is None:
                    raise RuntimeError("PostgreSQL backend unavailable")
                with self.db.backend.transaction(conn._conn):
                    conn.execute("SELECT set_config('app.current_user_id', ?, true)", (self.owner,))
                    yield conn

    def _row(self, conn: Any, entity: str, entity_id: str) -> dict[str, Any] | None:
        query, owner_field, decode = {
            "run": (
                "SELECT r.* FROM evaluation_runs r JOIN evaluations e ON e.id = r.eval_id "
                "WHERE r.id = ? AND e.deleted_at IS NULL",
                "e.created_by",
                self.db._row_to_run_dict,
            ),
            "evaluation": (
                "SELECT * FROM evaluations WHERE id = ? AND deleted_at IS NULL",
                "created_by",
                self.db._row_to_eval_dict,
            ),
            "dataset": ("SELECT * FROM datasets WHERE id = ?", "created_by", self.db._row_to_dataset_dict),
        }[entity]
        query, params = self.db._append_user_filter(query, [entity_id], owner_field, self.owner)
        stored = conn.execute(query, params).fetchone()
        if stored is None:
            return None
        row = decode(stored)
        if entity == "run":
            row["webhook_url"] = stored["webhook_url"]
        return row

    def _legacy_compatible(self, conn: Any, row: dict[str, Any]) -> bool:
        observed = {key: row.get(key) for key in self.payload}
        if self.entity == "evaluation" and self.payload.get("dataset"):
            inline = self._row(conn, "dataset", row["dataset_id"])
            if not inline:
                return False
            observed.update(dataset=inline["samples"], dataset_id=None)
        if self.entity == "run":
            # Historical runs never stored dataset_override or their transient judge handle.
            observed.update(dataset_override=None, target_model=row["target_model"] or None)
        return _digest(observed) == self.digest

    def lookup(self, conn: Any) -> Creation | None:
        receipt = conn.execute(
            """
            SELECT k.entity_id, r.request_digest, r.dispatch_pending FROM idempotency_keys k
            LEFT JOIN evaluation_create_receipts r USING (user_id, entity_type, idempotency_key)
            WHERE k.user_id = ? AND k.entity_type = ? AND k.idempotency_key = ?""",
            self.scope,
        ).fetchone()
        if receipt is None:
            return None
        row = self._row(conn, self.entity, receipt["entity_id"])
        compatible = row is not None and (
            self._legacy_compatible(conn, row)
            if receipt["request_digest"] is None
            else receipt["request_digest"] == self.digest
        )
        if row is None or not compatible:
            raise CreateConflict("Idempotency key conflicts with this request.")
        return Creation(row, True, bool(receipt["dispatch_pending"]) and row.get("status") == "pending")

    def read(self) -> Creation | None:
        with self.transaction(write=False) as conn:
            return self.lookup(conn)

    def publish(self, audit: Callable[[str], None]) -> Creation:
        """Claim the unique scope, insert its business rows, and audit only the winner."""
        prefix = {"run": "run", "evaluation": "eval", "dataset": "dataset"}[self.entity]
        entity_id = f"{prefix}_{uuid4().hex[:12]}"
        with self.transaction() as conn:
            winner = conn.execute(
                """
                INSERT INTO idempotency_keys (user_id, entity_type, idempotency_key, entity_id)
                VALUES (?, ?, ?, ?) ON CONFLICT (user_id, entity_type, idempotency_key) DO NOTHING
                RETURNING entity_id""",
                (*self.scope, entity_id),
            ).fetchone()
            if not winner:
                prior = self.lookup(conn)
                if prior is None:
                    raise CreateConflict("Idempotency key changed during replay.")
                return prior
            data = self.payload
            cursor = conn.cursor()
            if self.entity == "dataset":
                self.db.insert_dataset(cursor, **data, created_by=self.owner, dataset_id=entity_id)
            elif self.entity == "evaluation":
                dataset_id = data["dataset_id"]
                if dataset_id:
                    query, params = self.db._append_user_filter(
                        "SELECT id FROM datasets WHERE id = ?", [dataset_id], "created_by", self.owner
                    )
                    if conn.execute(query, params).fetchone() is None:
                        raise ValueError("Dataset not found")
                if data["dataset"] and not dataset_id:
                    dataset_id, _ = self.db.insert_dataset(
                        cursor,
                        name=f"{data['name']}_dataset",
                        samples=data["dataset"],
                        description=f"Dataset for {data['name']}",
                        metadata=None,
                        created_by=self.owner,
                    )
                self.db.insert_evaluation(
                    cursor,
                    entity_id,
                    data["name"],
                    data["description"],
                    data["eval_type"],
                    data["eval_spec"],
                    dataset_id,
                    self.owner,
                    data["metadata"],
                )
            else:
                if not self._row(conn, "evaluation", data["eval_id"]):
                    raise ValueError("Evaluation not found")
                self.db.insert_run(
                    cursor, entity_id, data["eval_id"], data["target_model"], data["config"], data["webhook_url"]
                )
                if self.dispatch_request is not None:
                    enqueue(cursor, entity_id, self.owner, self.dispatch_request)
            conn.execute(
                """
                INSERT INTO evaluation_create_receipts (user_id, entity_type, idempotency_key, request_digest, dispatch_pending)
                VALUES (?, ?, ?, ?, ?)""",
                (*self.scope, self.digest, self.entity == "run"),
            )
            row = self._row(conn, self.entity, entity_id)
            if row is None:
                raise RuntimeError("Could not retrieve created evaluation resource")
            audit(entity_id)
            return Creation(row, False, self.entity == "run")

    def handoff(self, run_id: str, schedule: Callable[[], None]) -> None:
        """Roll back the pending acknowledgement if the in-process scheduler rejects the handoff."""
        with self.transaction() as conn:
            claimed = conn.execute(
                """
                UPDATE evaluation_create_receipts SET dispatch_pending = FALSE
                WHERE user_id = ? AND entity_type = ? AND idempotency_key = ? AND request_digest = ?
                    AND dispatch_pending = TRUE AND EXISTS (
                        SELECT 1 FROM idempotency_keys k JOIN evaluation_runs r ON r.id = k.entity_id
                        WHERE k.user_id = ? AND k.entity_type = ? AND k.idempotency_key = ?
                          AND r.id = ? AND r.status = 'pending'
                    ) RETURNING idempotency_key""",
                (*self.scope, self.digest, *self.scope, run_id),
            ).fetchone()
            if claimed:
                # A retained, undispatched receipt can predate the recovery table.
                if self.dispatch_request is not None:
                    enqueue(conn.cursor(), run_id, self.owner, self.dispatch_request)
                schedule()
