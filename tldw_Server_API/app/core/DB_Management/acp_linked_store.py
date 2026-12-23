"""Transactional SQLite DAO for linked ACP branch fences and operation receipts."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, TypeGuard

from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
    BranchRef,
    LinkedACPError,
    LinkedCapacityLimits,
    OperationReceipt,
    SourceCut,
    StopEvidence,
    can_release_runtime_slot,
    canonical_messages_bytes,
    compute_source_cut_fingerprint,
    replay_or_conflict,
    validate_restorable_messages,
)
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import (
    ACPSessionsDB,
    _linked_anchor_expired_seconds,
    _linked_retention_anchor_raw,
)
from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc

_VALID_OPERATION_KINDS = frozenset({"create", "prompt", "reopen", "stop"})
_VALID_HISTORY_STATUSES = frozenset({"none", "saved", "expired", "unavailable"})
_MAX_IDENTIFIER_LENGTH = 256


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_exact_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_identifier(value: object) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > _MAX_IDENTIFIER_LENGTH:
        raise LinkedACPError("invalid_operation_claim")
    return value


def _validate_non_negative_int(value: object) -> int:
    if not _is_exact_int(value) or value < 0 or value > (1 << 63) - 1:
        raise LinkedACPError("invalid_operation_claim")
    return int(value)


def _validate_positive_int(value: object) -> int:
    if not _is_exact_int(value) or value < 1 or value > (1 << 63) - 1:
        raise LinkedACPError("invalid_operation_claim")
    return int(value)


def _validate_branch(branch: object) -> BranchRef:
    if not isinstance(branch, BranchRef):
        raise LinkedACPError("invalid_operation_claim")
    return branch


def _is_receipt_stopped(row: sqlite3.Row) -> bool:
    return bool(row["not_created"]) or (bool(row["runtime_stopped"]) and bool(row["resources_destroyed"]))


def _normalize_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class ACPLinkedStore:
    """Manage fenced linked ACP operation receipts and branch lineage in SQLite."""

    def __init__(self, db: ACPSessionsDB) -> None:
        self._db = db

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        conn = self._db._get_conn()
        started = not conn.in_transaction
        if started:
            conn.execute("BEGIN IMMEDIATE")
        else:
            conn.execute("SAVEPOINT acp_linked_op")
        try:
            yield conn
            if started:
                conn.commit()
            else:
                conn.execute("RELEASE acp_linked_op")
        except BaseException:
            if conn.in_transaction:
                if started:
                    conn.rollback()
                else:
                    conn.execute("ROLLBACK TO acp_linked_op")
                    conn.execute("RELEASE acp_linked_op")
            raise

    @staticmethod
    def _row_to_receipt(row: sqlite3.Row, *, history_revision: int = 0) -> OperationReceipt:
        row_keys = set(row.keys())
        return OperationReceipt(
            receipt_id=row["receipt_id"],
            branch=BranchRef(
                user_id=row["user_id"],
                run_id=row["run_id"],
                branch_id=row["branch_id"],
            ),
            generation=row["generation"],
            kind=row["kind"],
            state=row["state"],
            input_fingerprint=row["input_fingerprint"],
            session_id=row["session_id"],
            turn_id=row["turn_id"],
            job_key=row["job_key"],
            owner_id=row["owner_id"],
            epoch=row["epoch"],
            expected_generation=row["expected_generation"],
            expected_history_revision=row["expected_history_revision"],
            history_revision=history_revision,
            runtime_state=row["runtime_state"],
            cleanup_handle=row["cleanup_handle"],
            runtime_stopped=bool(row["runtime_stopped"]),
            resources_destroyed=bool(row["resources_destroyed"]),
            not_created=bool(row["not_created"]),
            refs_reconciled=bool(row["refs_reconciled"]),
            reconcile_attempts=(
                int(row["reconcile_attempts"])
                if "reconcile_attempts" in row_keys and row["reconcile_attempts"] is not None
                else 0
            ),
            reconcile_error_code=row["reconcile_error_code"] if "reconcile_error_code" in row_keys else None,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            completed_at=row["completed_at"],
        )

    @staticmethod
    def _fetch_fence(conn: sqlite3.Connection, branch: BranchRef) -> sqlite3.Row | None:
        row = conn.execute(
            """
            SELECT user_id, run_id, branch_id, current_generation, stopped_generation,
                   stopped_not_created, stopped_replay_window_seconds, history_revision,
                   latest_session_id, root_session_id, active_receipt_id, updated_at
            FROM acp_linked_branch_fences
            WHERE user_id = ? AND run_id = ? AND branch_id = ?
            """,
            (branch.user_id, branch.run_id, branch.branch_id),
        ).fetchone()
        return row if isinstance(row, sqlite3.Row) else None

    @staticmethod
    def _is_reclaimed_generation_stopped(
        conn: sqlite3.Connection,
        branch: BranchRef,
        generation: int,
        stopped_gen: int,
    ) -> bool:
        """Return True only when a receipt-less generation is proven stopped with no live state."""
        if stopped_gen < generation:
            return False
        unreleased = conn.execute(
            """
            SELECT 1
            FROM acp_linked_capacity_reservations r
            LEFT JOIN acp_linked_operation_receipts o ON o.receipt_id = r.receipt_id
            LEFT JOIN sessions s ON s.session_id = r.session_id AND s.linked_run_id IS NOT NULL
            WHERE r.runtime_slots > 0
              AND r.runtime_released = 0
              AND (
                  (o.user_id = ? AND o.run_id = ? AND o.branch_id = ? AND o.generation = ?)
                  OR (s.user_id = ? AND s.linked_run_id = ? AND s.linked_branch_id = ? AND s.linked_generation = ?)
              )
            LIMIT 1
            """,
            (
                branch.user_id,
                branch.run_id,
                branch.branch_id,
                generation,
                branch.user_id,
                branch.run_id,
                branch.branch_id,
                generation,
            ),
        ).fetchone()
        if unreleased is not None:
            return False
        live_session = conn.execute(
            """
            SELECT 1
            FROM sessions
            WHERE linked_run_id IS NOT NULL
              AND user_id = ? AND linked_run_id = ? AND linked_branch_id = ? AND linked_generation = ?
              AND (status != 'closed' OR linked_teardown_verified = 0)
            LIMIT 1
            """,
            (branch.user_id, branch.run_id, branch.branch_id, generation),
        ).fetchone()
        return live_session is None

    def _history_revision_for_row(self, conn: sqlite3.Connection, row: sqlite3.Row) -> int:
        fence = conn.execute(
            """
            SELECT history_revision
            FROM acp_linked_branch_fences
            WHERE user_id = ? AND run_id = ? AND branch_id = ?
            """,
            (row["user_id"], row["run_id"], row["branch_id"]),
        ).fetchone()
        return int(fence["history_revision"]) if fence is not None else int(row["expected_history_revision"])

    def get_branch_fence(self, branch: BranchRef) -> dict[str, Any] | None:
        """Return the durable branch fence row, or None if not yet initialized."""
        validated = _validate_branch(branch)
        conn = self._db._get_conn()
        row = self._fetch_fence(conn, validated)
        return dict(row) if row is not None else None

    def get_operation(self, branch: BranchRef, key: str, kind: str) -> OperationReceipt | None:
        """Fetch an operation receipt by branch, idempotency key, and kind."""
        validated = _validate_branch(branch)
        validated_key = _validate_identifier(key)
        if not isinstance(kind, str) or kind not in _VALID_OPERATION_KINDS:
            raise LinkedACPError("invalid_operation_claim")
        conn = self._db._get_conn()
        row = conn.execute(
            """
            SELECT *
            FROM acp_linked_operation_receipts
            WHERE user_id = ? AND run_id = ? AND branch_id = ? AND kind = ? AND idempotency_key = ?
            """,
            (validated.user_id, validated.run_id, validated.branch_id, kind, validated_key),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_receipt(row, history_revision=self._history_revision_for_row(conn, row))

    def get_operation_by_id(self, receipt_id: str) -> OperationReceipt | None:
        """Fetch an operation receipt by its durable receipt identifier."""
        validated_id = _validate_identifier(receipt_id)
        conn = self._db._get_conn()
        row = conn.execute(
            "SELECT * FROM acp_linked_operation_receipts WHERE receipt_id = ?",
            (validated_id,),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_receipt(row, history_revision=self._history_revision_for_row(conn, row))

    def list_branch_operations(
        self,
        branch: BranchRef,
        *,
        generation: int | None = None,
        limit: int = 20,
    ) -> list[OperationReceipt]:
        """List recent operation receipts for one branch, optionally filtered by generation."""
        validated = _validate_branch(branch)
        if generation is not None:
            _validate_non_negative_int(generation)
        if not _is_exact_int(limit):
            raise ValueError("limit must be an exact integer")
        if limit <= 0:
            return []
        bounded_limit = min(limit, 200)
        conn = self._db._get_conn()
        if generation is not None:
            rows = conn.execute(
                """
                SELECT *
                FROM acp_linked_operation_receipts
                WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
                ORDER BY CASE
                    WHEN state = 'recovery_required' THEN 0
                    WHEN state = 'pending' THEN 1
                    WHEN kind IN ('create', 'reopen', 'stop') THEN 2
                    ELSE 3
                END ASC,
                updated_at DESC,
                receipt_id DESC
                LIMIT ?
                """,
                (validated.user_id, validated.run_id, validated.branch_id, generation, bounded_limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT *
                FROM acp_linked_operation_receipts
                WHERE user_id = ? AND run_id = ? AND branch_id = ?
                ORDER BY CASE
                    WHEN state = 'recovery_required' THEN 0
                    WHEN state = 'pending' THEN 1
                    WHEN kind IN ('create', 'reopen', 'stop') THEN 2
                    ELSE 3
                END ASC,
                generation DESC,
                updated_at DESC,
                receipt_id DESC
                LIMIT ?
                """,
                (validated.user_id, validated.run_id, validated.branch_id, bounded_limit),
            ).fetchall()
        return [self._row_to_receipt(row, history_revision=self._history_revision_for_row(conn, row)) for row in rows]

    def list_stale_operations(
        self,
        *,
        before: datetime,
        kinds: tuple[str, ...] = ("create", "reopen", "stop", "prompt"),
        limit: int = 50,
        max_attempts: int | None = None,
    ) -> list[OperationReceipt]:
        """Return bounded pending/recovery_required receipts eligible for reconciliation."""
        if not _is_exact_int(limit):
            raise ValueError("limit must be an exact integer")
        if max_attempts is not None and (not _is_exact_int(max_attempts) or max_attempts < 1):
            raise ValueError("max_attempts must be a positive exact integer")
        if limit <= 0 or not kinds:
            return []
        validated_kinds = tuple(k for k in kinds if isinstance(k, str) and k in _VALID_OPERATION_KINDS)
        if not validated_kinds:
            return []
        cutoff_iso = _normalize_utc(before).isoformat()
        bounded_limit = min(limit, 500)
        placeholders = ", ".join("?" for _ in validated_kinds)
        attempt_clause = ""
        params: list[Any] = [*validated_kinds, cutoff_iso]
        if max_attempts is not None:
            attempt_clause = " AND reconcile_attempts < ?"
            params.append(max_attempts)
        params.append(bounded_limit)
        conn = self._db._get_conn()
        rows = conn.execute(
            f"""
            SELECT *
            FROM acp_linked_operation_receipts
            WHERE state IN ('pending', 'recovery_required')
              AND NOT (kind = 'prompt' AND state = 'recovery_required')
              AND kind IN ({placeholders})
              AND updated_at <= ?{attempt_clause}
            ORDER BY updated_at ASC, receipt_id ASC
            LIMIT ?
            """,  # nosec B608
            tuple(params),
        ).fetchall()
        return [self._row_to_receipt(row, history_revision=self._history_revision_for_row(conn, row)) for row in rows]

    def record_reconcile_attempt(
        self,
        receipt_id: str,
        *,
        error_code: str | None = None,
        now: datetime | None = None,
    ) -> OperationReceipt:
        """Increment durable per-receipt reconciliation attempt count with a sanitized error code."""
        validated_receipt_id = _validate_identifier(receipt_id)
        sanitized_code: str | None = None
        if isinstance(error_code, str) and error_code.strip():
            sanitized_code = error_code.strip()[:_MAX_IDENTIFIER_LENGTH]
        now_iso = _normalize_utc(now).isoformat() if now is not None else _utcnow_iso()
        with self._write_tx() as conn:
            cursor = conn.execute(
                """
                UPDATE acp_linked_operation_receipts
                SET reconcile_attempts = reconcile_attempts + 1,
                    reconcile_error_code = ?,
                    updated_at = ?
                WHERE receipt_id = ?
                """,
                (sanitized_code, now_iso, validated_receipt_id),
            )
            if cursor.rowcount != 1:
                raise LinkedACPError("operation_not_found")
            row = conn.execute(
                "SELECT * FROM acp_linked_operation_receipts WHERE receipt_id = ?",
                (validated_receipt_id,),
            ).fetchone()
            assert row is not None  # nosec B101
            return self._row_to_receipt(row, history_revision=self._history_revision_for_row(conn, row))

    def list_unreconciled_stopped_generations(self, *, limit: int = 50) -> list[tuple[BranchRef, int]]:
        """List verified-stopped branch generations that still hold refs_reconciled = 0 receipts."""
        if not _is_exact_int(limit):
            raise ValueError("limit must be an exact integer")
        if limit <= 0:
            return []
        bounded_limit = min(limit, 500)
        conn = self._db._get_conn()
        rows = conn.execute(
            """
            SELECT user_id, run_id, branch_id, generation
            FROM acp_linked_operation_receipts
            WHERE generation >= 1
            GROUP BY user_id, run_id, branch_id, generation
            HAVING SUM(CASE WHEN refs_reconciled = 0 THEN 1 ELSE 0 END) > 0
               AND SUM(CASE WHEN state = 'pending' THEN 1 ELSE 0 END) = 0
               AND SUM(CASE WHEN kind IN ('create', 'reopen', 'stop') THEN 1 ELSE 0 END) > 0
               AND SUM(CASE
                   WHEN kind IN ('create', 'reopen', 'stop')
                        AND (
                            state != 'completed'
                            OR runtime_state != 'stopped'
                            OR (not_created = 0 AND NOT (runtime_stopped = 1 AND resources_destroyed = 1))
                        )
                   THEN 1 ELSE 0
               END) = 0
            ORDER BY MAX(updated_at) ASC, user_id ASC, run_id ASC, branch_id ASC, generation ASC
            LIMIT ?
            """,
            (bounded_limit,),
        ).fetchall()
        return [
            (BranchRef(user_id=int(r["user_id"]), run_id=str(r["run_id"]), branch_id=str(r["branch_id"])), int(r["generation"]))
            for r in rows
        ]

    def claim_operation(
        self,
        branch: BranchRef,
        expected_generation: int,
        expected_history_revision: int,
        key: str,
        kind: str,
        input_fingerprint: str,
    ) -> OperationReceipt:
        """Atomically replay or claim a fenced linked ACP operation receipt."""
        receipt, _ = self.claim_operation_with_status(
            branch,
            expected_generation,
            expected_history_revision,
            key,
            kind,
            input_fingerprint,
        )
        return receipt

    def claim_operation_with_status(
        self,
        branch: BranchRef,
        expected_generation: int,
        expected_history_revision: int,
        key: str,
        kind: str,
        input_fingerprint: str,
    ) -> tuple[OperationReceipt, bool]:
        """Atomically replay or claim a receipt and return (receipt, is_new)."""
        validated = _validate_branch(branch)
        exp_gen = _validate_non_negative_int(expected_generation)
        exp_rev = _validate_non_negative_int(expected_history_revision)
        validated_key = _validate_identifier(key)
        validated_fp = _validate_identifier(input_fingerprint)
        if not isinstance(kind, str) or kind not in _VALID_OPERATION_KINDS:
            raise LinkedACPError("invalid_operation_claim")

        now = _utcnow_iso()
        with self._write_tx() as conn:
            existing = conn.execute(
                """
                SELECT *
                FROM acp_linked_operation_receipts
                WHERE user_id = ? AND run_id = ? AND branch_id = ? AND kind = ? AND idempotency_key = ?
                """,
                (validated.user_id, validated.run_id, validated.branch_id, kind, validated_key),
            ).fetchone()
            if existing is not None:
                receipt = self._row_to_receipt(
                    existing, history_revision=self._history_revision_for_row(conn, existing)
                )
                return (
                    replay_or_conflict(
                        receipt,
                        input_fingerprint=validated_fp,
                        expected_generation=exp_gen,
                        expected_history_revision=exp_rev,
                    ),
                    False,
                )

            fence = self._fetch_fence(conn, validated)
            if fence is None:
                conn.execute(
                    """
                    INSERT INTO acp_linked_branch_fences (
                        user_id, run_id, branch_id, current_generation, history_revision,
                        latest_session_id, root_session_id, active_receipt_id, updated_at
                    ) VALUES (?, ?, ?, 0, 0, NULL, NULL, NULL, ?)
                    """,
                    (validated.user_id, validated.run_id, validated.branch_id, now),
                )
                fence = self._fetch_fence(conn, validated)
            assert fence is not None  # nosec B101

            current_gen = int(fence["current_generation"])
            stopped_gen = int(fence["stopped_generation"])
            current_rev = int(fence["history_revision"])
            if current_gen != exp_gen or current_rev != exp_rev:
                raise LinkedACPError("stale_branch_generation")

            receipt_id = uuid.uuid4().hex
            session_id: str | None = None
            turn_id: str | None = None
            state = "pending"
            runtime_state = "not_created"
            runtime_stopped = 0
            resources_destroyed = 0
            not_created = 0
            refs_reconciled = 0
            completed_at: str | None = None
            generation = current_gen
            next_active_receipt_id: str | None = receipt_id

            if kind in {"create", "reopen"}:
                self._check_can_claim_create(conn, validated, current_gen, stopped_gen)
                generation = current_gen + 1
                runtime_state = "creating"
            elif kind == "prompt":
                if current_gen < 1:
                    raise LinkedACPError("invalid_operation_claim")
                self._check_can_claim_prompt(conn, validated, current_gen, stopped_gen)
                turn_id = uuid.uuid4().hex
                session_id = fence["latest_session_id"]
                runtime_state = "active" if session_id is not None else "not_created"
            else:  # kind == "stop"
                if current_gen < 1:
                    raise LinkedACPError("invalid_operation_claim")
                gen_lifecycle_rows = conn.execute(
                    """
                    SELECT kind, state, runtime_state, session_id,
                           runtime_stopped, resources_destroyed, not_created, refs_reconciled
                    FROM acp_linked_operation_receipts
                    WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
                      AND kind IN ('create', 'reopen', 'stop')
                    """,
                    (validated.user_id, validated.run_id, validated.branch_id, current_gen),
                ).fetchall()
                bound_create = next(
                    (
                        r
                        for r in gen_lifecycle_rows
                        if r["kind"] in {"create", "reopen"} and r["session_id"] is not None
                    ),
                    None,
                )
                session_id = bound_create["session_id"] if bound_create is not None else None
                already_stopped_from_rows = bool(gen_lifecycle_rows) and all(
                    r["state"] not in {"pending", "recovery_required"}
                    and r["runtime_state"] == "stopped"
                    and _is_receipt_stopped(r)
                    for r in gen_lifecycle_rows
                )
                already_stopped_reclaimed = not gen_lifecycle_rows and self._is_reclaimed_generation_stopped(
                    conn, validated, current_gen, stopped_gen
                )
                if already_stopped_from_rows:
                    sample = bound_create if bound_create is not None else gen_lifecycle_rows[0]
                    state = "completed"
                    runtime_state = "stopped"
                    runtime_stopped = int(bool(sample["runtime_stopped"]))
                    resources_destroyed = int(bool(sample["resources_destroyed"]))
                    not_created = int(bool(sample["not_created"]))
                    refs_reconciled = int(all(int(r["refs_reconciled"]) == 1 for r in gen_lifecycle_rows))
                    completed_at = now
                    next_active_receipt_id = fence["active_receipt_id"]
                elif already_stopped_reclaimed:
                    state = "completed"
                    runtime_state = "stopped"
                    if bool(fence["stopped_not_created"]):
                        runtime_stopped, resources_destroyed, not_created = 0, 0, 1
                        session_id = None
                    else:
                        runtime_stopped, resources_destroyed, not_created = 1, 1, 0
                        gen_sess = conn.execute(
                            """
                            SELECT session_id
                            FROM sessions
                            WHERE user_id = ? AND linked_run_id = ? AND linked_branch_id = ? AND linked_generation = ?
                            LIMIT 1
                            """,
                            (validated.user_id, validated.run_id, validated.branch_id, current_gen),
                        ).fetchone()
                        session_id = str(gen_sess["session_id"]) if gen_sess is not None else None
                    refs_reconciled = 1
                    completed_at = now
                    next_active_receipt_id = fence["active_receipt_id"]
                else:
                    runtime_state = "stopping"

            conn.execute(
                """
                UPDATE acp_linked_branch_fences
                SET current_generation = ?, active_receipt_id = ?, updated_at = ?
                WHERE user_id = ? AND run_id = ? AND branch_id = ?
                """,
                (generation, next_active_receipt_id, now, validated.user_id, validated.run_id, validated.branch_id),
            )
            conn.execute(
                """
                INSERT INTO acp_linked_operation_receipts (
                    receipt_id, user_id, run_id, branch_id, generation,
                    expected_generation, expected_history_revision,
                    kind, idempotency_key, input_fingerprint,
                    state, runtime_state, session_id, turn_id,
                    runtime_stopped, resources_destroyed, not_created, refs_reconciled,
                    created_at, updated_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt_id,
                    validated.user_id,
                    validated.run_id,
                    validated.branch_id,
                    generation,
                    exp_gen,
                    exp_rev,
                    kind,
                    validated_key,
                    validated_fp,
                    state,
                    runtime_state,
                    session_id,
                    turn_id,
                    runtime_stopped,
                    resources_destroyed,
                    not_created,
                    refs_reconciled,
                    now,
                    now,
                    completed_at,
                ),
            )
            inserted = conn.execute(
                "SELECT * FROM acp_linked_operation_receipts WHERE receipt_id = ?",
                (receipt_id,),
            ).fetchone()
            assert inserted is not None  # nosec B101
            return self._row_to_receipt(inserted, history_revision=current_rev), True

    @classmethod
    def _check_can_claim_create(
        cls,
        conn: sqlite3.Connection,
        branch: BranchRef,
        current_gen: int,
        stopped_gen: int,
    ) -> None:
        blocking_create = conn.execute(
            """
            SELECT state, runtime_state
            FROM acp_linked_operation_receipts
            WHERE user_id = ? AND run_id = ? AND branch_id = ?
              AND kind IN ('create', 'reopen')
              AND state IN ('pending', 'recovery_required')
            ORDER BY CASE
                WHEN state = 'recovery_required' THEN 0
                WHEN runtime_state IN ('active', 'stopping', 'unknown') THEN 1
                ELSE 2
            END
            LIMIT 1
            """,
            (branch.user_id, branch.run_id, branch.branch_id),
        ).fetchone()
        if blocking_create is not None and blocking_create["state"] == "recovery_required":
            raise LinkedACPError("recovery_required")

        rows: list[sqlite3.Row] = []
        if current_gen >= 1:
            rows = conn.execute(
                """
                SELECT kind, state, runtime_stopped, resources_destroyed, not_created
                FROM acp_linked_operation_receipts
                WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
                  AND kind IN ('create', 'reopen', 'stop')
                """,
                (branch.user_id, branch.run_id, branch.branch_id, current_gen),
            ).fetchall()
            if any(row["state"] == "recovery_required" for row in rows):
                raise LinkedACPError("recovery_required")
            if any(row["kind"] == "stop" and row["state"] == "pending" for row in rows):
                raise LinkedACPError("cleanup_pending")

        if blocking_create is not None:
            if blocking_create["runtime_state"] in {"active", "stopping", "unknown"}:
                raise LinkedACPError("cleanup_pending")
            raise LinkedACPError("operation_in_progress")
        if current_gen < 1:
            return
        if not rows:
            if cls._is_reclaimed_generation_stopped(conn, branch, current_gen, stopped_gen):
                return
            raise LinkedACPError("cleanup_pending")
        if any(_is_receipt_stopped(row) for row in rows):
            return
        raise LinkedACPError("cleanup_pending")

    @staticmethod
    def _check_can_claim_prompt(
        conn: sqlite3.Connection,
        branch: BranchRef,
        current_gen: int,
        stopped_gen: int,
    ) -> None:
        rows = conn.execute(
            """
            SELECT kind, state, runtime_state, session_id, runtime_stopped, resources_destroyed, not_created
            FROM acp_linked_operation_receipts
            WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
            """,
            (branch.user_id, branch.run_id, branch.branch_id, current_gen),
        ).fetchall()
        if any(row["state"] == "recovery_required" or row["runtime_state"] == "unknown" for row in rows):
            raise LinkedACPError("recovery_required")
        if any(row["kind"] == "stop" for row in rows):
            raise LinkedACPError("cleanup_pending")
        create_rows = [row for row in rows if row["kind"] in {"create", "reopen"}]
        for row in create_rows:
            if row["runtime_state"] in {"stopping", "stopped"} or _is_receipt_stopped(row):
                raise LinkedACPError("cleanup_pending")
        if not create_rows and stopped_gen >= current_gen:
            raise LinkedACPError("cleanup_pending")
        if not create_rows or any(row["runtime_state"] != "active" or row["session_id"] is None for row in create_rows):
            raise LinkedACPError("operation_in_progress")
        if any(row["kind"] == "prompt" and row["state"] == "pending" for row in rows):
            raise LinkedACPError("prompt_in_progress")

    def record_runtime(self, receipt_id: str, session_id: str, owner_id: str, epoch: int) -> None:
        """Bind a runtime session, owner, and monotonic epoch to a live receipt."""
        validated_receipt_id = _validate_identifier(receipt_id)
        validated_session_id = _validate_identifier(session_id)
        validated_owner_id = _validate_identifier(owner_id)
        validated_epoch = _validate_positive_int(epoch)
        now = _utcnow_iso()

        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM acp_linked_operation_receipts WHERE receipt_id = ?",
                (validated_receipt_id,),
            ).fetchone()
            if row is None:
                raise LinkedACPError("operation_not_found")
            is_initial_create_bind = row["kind"] in {"create", "reopen"} and row["session_id"] is None
            if (
                row["state"] == "recovery_required"
                or bool(row["runtime_stopped"])
                or bool(row["resources_destroyed"])
                or bool(row["not_created"])
                or row["runtime_state"] in {"stopped", "unknown"}
                or (row["kind"] != "stop" and row["runtime_state"] == "stopping" and not is_initial_create_bind)
            ):
                raise LinkedACPError("invalid_operation_claim")

            fence = conn.execute(
                """
                SELECT current_generation
                FROM acp_linked_branch_fences
                WHERE user_id = ? AND run_id = ? AND branch_id = ?
                """,
                (row["user_id"], row["run_id"], row["branch_id"]),
            ).fetchone()
            if fence is not None and int(fence["current_generation"]) > int(row["generation"]):
                raise LinkedACPError("stale_branch_generation")

            gen_rows = conn.execute(
                """
                SELECT kind, state, session_id, owner_id, epoch
                FROM acp_linked_operation_receipts
                WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
                """,
                (row["user_id"], row["run_id"], row["branch_id"], row["generation"]),
            ).fetchall()
            if any(gen_row["state"] == "recovery_required" for gen_row in gen_rows):
                raise LinkedACPError("recovery_required")
            has_stop_sibling = any(gen_row["kind"] == "stop" for gen_row in gen_rows)
            if row["kind"] != "stop" and not is_initial_create_bind and has_stop_sibling:
                raise LinkedACPError("cleanup_pending")

            current_epoch = row["epoch"]
            if current_epoch is not None and validated_epoch < int(current_epoch):
                raise LinkedACPError("stale_owner_epoch")
            if row["owner_id"] is not None and row["owner_id"] != validated_owner_id:
                if current_epoch is not None and validated_epoch <= int(current_epoch):
                    raise LinkedACPError("stale_owner_epoch")

            max_gen_epoch = max(
                (int(gen_row["epoch"]) for gen_row in gen_rows if gen_row["epoch"] is not None), default=None
            )
            if max_gen_epoch is not None:
                if validated_epoch < max_gen_epoch:
                    raise LinkedACPError("stale_owner_epoch")
                if validated_epoch == max_gen_epoch and any(
                    gen_row["epoch"] == max_gen_epoch
                    and gen_row["owner_id"] is not None
                    and gen_row["owner_id"] != validated_owner_id
                    for gen_row in gen_rows
                ):
                    raise LinkedACPError("stale_owner_epoch")

            if row["session_id"] is not None and row["session_id"] != validated_session_id:
                raise LinkedACPError("invalid_operation_claim")

            if row["kind"] in {"create", "reopen"}:
                next_runtime_state = (
                    "stopping" if (row["runtime_state"] == "stopping" or has_stop_sibling) else "active"
                )
                conn.execute(
                    """
                    UPDATE acp_linked_operation_receipts
                    SET session_id = ?, owner_id = ?, epoch = ?, runtime_state = ?, updated_at = ?
                    WHERE receipt_id = ?
                    """,
                    (
                        validated_session_id,
                        validated_owner_id,
                        validated_epoch,
                        next_runtime_state,
                        now,
                        validated_receipt_id,
                    ),
                )
                if has_stop_sibling:
                    conn.execute(
                        """
                        UPDATE acp_linked_operation_receipts
                        SET session_id = ?, updated_at = ?
                        WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
                          AND kind = 'stop' AND session_id IS NULL
                        """,
                        (
                            validated_session_id,
                            now,
                            row["user_id"],
                            row["run_id"],
                            row["branch_id"],
                            row["generation"],
                        ),
                    )
                conn.execute(
                    """
                    UPDATE acp_linked_capacity_reservations
                    SET session_id = ?, updated_at = ?
                    WHERE receipt_id = ?
                    """,
                    (validated_session_id, now, validated_receipt_id),
                )
                conn.execute(
                    """
                    UPDATE acp_linked_branch_fences
                    SET latest_session_id = ?,
                        root_session_id = COALESCE(root_session_id, ?),
                        updated_at = ?
                    WHERE user_id = ? AND run_id = ? AND branch_id = ?
                    """,
                    (
                        validated_session_id,
                        validated_session_id,
                        now,
                        row["user_id"],
                        row["run_id"],
                        row["branch_id"],
                    ),
                )
            else:
                bound_sessions = {
                    gen_row["session_id"]
                    for gen_row in gen_rows
                    if gen_row["kind"] in {"create", "reopen"} and gen_row["session_id"] is not None
                }
                if not bound_sessions or validated_session_id not in bound_sessions:
                    raise LinkedACPError("invalid_operation_claim")
                conn.execute(
                    """
                    UPDATE acp_linked_operation_receipts
                    SET session_id = ?, owner_id = ?, epoch = ?, updated_at = ?
                    WHERE receipt_id = ?
                    """,
                    (validated_session_id, validated_owner_id, validated_epoch, now, validated_receipt_id),
                )
                conn.execute(
                    """
                    UPDATE acp_linked_capacity_reservations
                    SET session_id = ?, updated_at = ?
                    WHERE receipt_id = ? AND session_id IS NULL
                    """,
                    (validated_session_id, now, validated_receipt_id),
                )

    def bind_recovered_runtime(self, receipt_id: str, session_id: str, owner_id: str, epoch: int) -> None:
        """Bind a discovered live runtime to an unbound pending/recovery_required create/reopen receipt."""
        validated_receipt_id = _validate_identifier(receipt_id)
        validated_session_id = _validate_identifier(session_id)
        validated_owner_id = _validate_identifier(owner_id)
        validated_epoch = _validate_positive_int(epoch)
        now = _utcnow_iso()

        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM acp_linked_operation_receipts WHERE receipt_id = ?",
                (validated_receipt_id,),
            ).fetchone()
            if row is None:
                raise LinkedACPError("operation_not_found")
            if (
                row["kind"] not in {"create", "reopen"}
                or row["state"] not in {"pending", "recovery_required"}
                or row["session_id"] is not None
                or bool(row["not_created"])
                or (bool(row["runtime_stopped"]) and bool(row["resources_destroyed"]))
            ):
                raise LinkedACPError("invalid_operation_claim")

            sess = conn.execute(
                """
                SELECT 1
                FROM sessions
                WHERE session_id = ? AND linked_run_id IS NOT NULL
                  AND user_id = ? AND linked_run_id = ? AND linked_branch_id = ? AND linked_generation = ?
                LIMIT 1
                """,
                (
                    validated_session_id,
                    row["user_id"],
                    row["run_id"],
                    row["branch_id"],
                    row["generation"],
                ),
            ).fetchone()
            if sess is None:
                raise LinkedACPError("operation_not_found")

            fence = conn.execute(
                """
                SELECT current_generation
                FROM acp_linked_branch_fences
                WHERE user_id = ? AND run_id = ? AND branch_id = ?
                """,
                (row["user_id"], row["run_id"], row["branch_id"]),
            ).fetchone()
            if fence is not None and int(fence["current_generation"]) > int(row["generation"]):
                raise LinkedACPError("stale_branch_generation")

            gen_rows = conn.execute(
                """
                SELECT owner_id, epoch
                FROM acp_linked_operation_receipts
                WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
                """,
                (row["user_id"], row["run_id"], row["branch_id"], row["generation"]),
            ).fetchall()
            max_gen_epoch = max(
                (int(gen_row["epoch"]) for gen_row in gen_rows if gen_row["epoch"] is not None), default=None
            )
            if max_gen_epoch is not None:
                if validated_epoch < max_gen_epoch:
                    raise LinkedACPError("stale_owner_epoch")
                if validated_epoch == max_gen_epoch and any(
                    gen_row["epoch"] == max_gen_epoch
                    and gen_row["owner_id"] is not None
                    and gen_row["owner_id"] != validated_owner_id
                    for gen_row in gen_rows
                ):
                    raise LinkedACPError("stale_owner_epoch")

            # Hold state='recovery_required' until stop evidence is positively verified.
            conn.execute(
                """
                UPDATE acp_linked_operation_receipts
                SET session_id = ?,
                    owner_id = ?,
                    epoch = ?,
                    state = 'recovery_required',
                    runtime_state = CASE
                        WHEN runtime_state IN ('not_created', 'creating', 'active') THEN 'unknown'
                        ELSE runtime_state
                    END,
                    updated_at = ?
                WHERE receipt_id = ?
                """,
                (validated_session_id, validated_owner_id, validated_epoch, now, validated_receipt_id),
            )
            conn.execute(
                """
                UPDATE acp_linked_operation_receipts
                SET session_id = ?, updated_at = ?
                WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
                  AND kind = 'stop' AND session_id IS NULL
                """,
                (validated_session_id, now, row["user_id"], row["run_id"], row["branch_id"], row["generation"]),
            )
            conn.execute(
                """
                UPDATE acp_linked_capacity_reservations
                SET session_id = ?, updated_at = ?
                WHERE receipt_id = ?
                   OR (
                       session_id IS NULL
                       AND receipt_id IN (
                           SELECT receipt_id
                           FROM acp_linked_operation_receipts
                           WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
                       )
                   )
                """,
                (
                    validated_session_id,
                    now,
                    validated_receipt_id,
                    row["user_id"],
                    row["run_id"],
                    row["branch_id"],
                    row["generation"],
                ),
            )
            conn.execute(
                """
                UPDATE acp_linked_branch_fences
                SET latest_session_id = ?,
                    root_session_id = COALESCE(root_session_id, ?),
                    updated_at = ?
                WHERE user_id = ? AND run_id = ? AND branch_id = ?
                """,
                (
                    validated_session_id,
                    validated_session_id,
                    now,
                    row["user_id"],
                    row["run_id"],
                    row["branch_id"],
                ),
            )

    @staticmethod
    def _validate_stop_evidence_for_row(row: sqlite3.Row, evidence: StopEvidence) -> None:
        if evidence.not_created and (
            evidence.runtime_stopped
            or evidence.resources_destroyed
            or row["session_id"] is not None
            or bool(row["runtime_stopped"])
            or bool(row["resources_destroyed"])
        ):
            raise LinkedACPError("stop_evidence_mismatch")
        if bool(row["not_created"]) and not evidence.not_created:
            raise LinkedACPError("stop_evidence_mismatch")
        if bool(row["runtime_stopped"]) and not evidence.runtime_stopped:
            raise LinkedACPError("stop_evidence_mismatch")
        if bool(row["resources_destroyed"]) and not evidence.resources_destroyed:
            raise LinkedACPError("stop_evidence_mismatch")

    @staticmethod
    def _validate_stop_owner_epoch(
        row: sqlite3.Row,
        sibling_rows: list[sqlite3.Row],
        *,
        owner_id: str | None,
        epoch: int | None,
    ) -> None:
        all_rows = [row, *sibling_rows]
        max_epoch = max((int(r["epoch"]) for r in all_rows if r["epoch"] is not None), default=None)
        if epoch is not None and max_epoch is not None:
            if epoch < max_epoch:
                raise LinkedACPError("stale_owner_epoch")
            if epoch > max_epoch:
                raise LinkedACPError("stop_evidence_mismatch")
        if owner_id is not None:
            if max_epoch is not None:
                if any(
                    r["epoch"] is not None
                    and int(r["epoch"]) == max_epoch
                    and r["owner_id"] is not None
                    and str(r["owner_id"]) != owner_id
                    for r in all_rows
                ):
                    raise LinkedACPError("stop_evidence_mismatch")
            elif any(r["owner_id"] is not None and str(r["owner_id"]) != owner_id for r in all_rows):
                raise LinkedACPError("stop_evidence_mismatch")

    def mark_stop(
        self,
        receipt_id: str,
        evidence: StopEvidence,
        *,
        owner_id: str | None = None,
        epoch: int | None = None,
    ) -> bool:
        """Persist stop evidence and return True only when stop completion is proven."""
        validated_receipt_id = _validate_identifier(receipt_id)
        validated_owner_id = _validate_identifier(owner_id) if owner_id is not None else None
        validated_epoch = _validate_positive_int(epoch) if epoch is not None else None
        if not isinstance(evidence, StopEvidence) or evidence.operation_id != validated_receipt_id:
            raise LinkedACPError("stop_evidence_mismatch")
        now = _utcnow_iso()

        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM acp_linked_operation_receipts WHERE receipt_id = ?",
                (validated_receipt_id,),
            ).fetchone()
            if row is None:
                raise LinkedACPError("operation_not_found")
            if row["kind"] not in {"create", "reopen", "stop"}:
                raise LinkedACPError("invalid_operation_claim")

            self._validate_stop_evidence_for_row(row, evidence)
            if evidence.not_created:
                existing_session = conn.execute(
                    """
                    SELECT 1
                    FROM sessions
                    WHERE linked_run_id IS NOT NULL
                      AND user_id = ? AND linked_run_id = ? AND linked_branch_id = ? AND linked_generation = ?
                    LIMIT 1
                    """,
                    (row["user_id"], row["run_id"], row["branch_id"], row["generation"]),
                ).fetchone()
                if existing_session is not None:
                    raise LinkedACPError("stop_evidence_mismatch")

            sibling_rows = conn.execute(
                """
                SELECT *
                FROM acp_linked_operation_receipts
                WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
                  AND receipt_id != ?
                """,
                (row["user_id"], row["run_id"], row["branch_id"], row["generation"], validated_receipt_id),
            ).fetchall()
            self._validate_stop_owner_epoch(row, sibling_rows, owner_id=validated_owner_id, epoch=validated_epoch)

            if row["kind"] == "stop":
                cascade_targets = [sib for sib in sibling_rows if sib["kind"] in {"create", "reopen"}]
            else:
                cascade_targets = [sib for sib in sibling_rows if sib["kind"] == "stop"]
            is_stopped = can_release_runtime_slot(evidence)
            for sib in cascade_targets:
                if row["kind"] == "stop" or is_stopped:
                    self._validate_stop_evidence_for_row(sib, evidence)

            if is_stopped:
                released_rows = [row]
                conn.execute(
                    """
                    UPDATE acp_linked_operation_receipts
                    SET runtime_stopped = ?,
                        resources_destroyed = ?,
                        not_created = ?,
                        runtime_state = 'stopped',
                        state = 'completed',
                        completed_at = COALESCE(completed_at, ?),
                        updated_at = ?
                    WHERE receipt_id = ?
                    """,
                    (
                        int(evidence.runtime_stopped),
                        int(evidence.resources_destroyed),
                        int(evidence.not_created),
                        now,
                        now,
                        validated_receipt_id,
                    ),
                )
                for sib in cascade_targets:
                    if row["kind"] == "stop" or sib["state"] in {"pending", "recovery_required"}:
                        released_rows.append(sib)
                        conn.execute(
                            """
                            UPDATE acp_linked_operation_receipts
                            SET runtime_stopped = ?,
                                resources_destroyed = ?,
                                not_created = ?,
                                runtime_state = 'stopped',
                                state = 'completed',
                                completed_at = COALESCE(completed_at, ?),
                                updated_at = ?
                            WHERE receipt_id = ?
                            """,
                            (
                                int(evidence.runtime_stopped),
                                int(evidence.resources_destroyed),
                                int(evidence.not_created),
                                now,
                                now,
                                sib["receipt_id"],
                            ),
                        )
                released_ids = [str(target["receipt_id"]) for target in released_rows]
                placeholders = ", ".join("?" for _ in released_ids)
                conn.execute(
                    f"""
                    UPDATE acp_linked_capacity_reservations
                    SET runtime_released = 1,
                        storage_released = CASE WHEN ? = 1 THEN 1 ELSE storage_released END,
                        updated_at = ?
                    WHERE receipt_id IN ({placeholders})
                    """,  # nosec B608
                    (int(evidence.not_created), now, *released_ids),
                )
                stopped_session_ids = sorted(
                    {str(target["session_id"]) for target in released_rows if target["session_id"] is not None}
                )
                if stopped_session_ids:
                    session_placeholders = ", ".join("?" for _ in stopped_session_ids)
                    conn.execute(
                        f"""
                        UPDATE sessions
                        SET status = 'closed',
                            linked_teardown_verified = 1
                        WHERE linked_run_id IS NOT NULL
                          AND (
                              session_id IN ({session_placeholders})
                              OR (user_id = ? AND linked_run_id = ? AND linked_branch_id = ? AND linked_generation = ?)
                          )
                        """,  # nosec B608
                        (
                            *stopped_session_ids,
                            row["user_id"],
                            row["run_id"],
                            row["branch_id"],
                            row["generation"],
                        ),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE sessions
                        SET status = 'closed',
                            linked_teardown_verified = 1
                        WHERE linked_run_id IS NOT NULL
                          AND user_id = ? AND linked_run_id = ? AND linked_branch_id = ? AND linked_generation = ?
                        """,
                        (row["user_id"], row["run_id"], row["branch_id"], row["generation"]),
                    )
                gen = int(row["generation"])
                nc = int(evidence.not_created)
                conn.execute(
                    """
                    UPDATE acp_linked_branch_fences
                    SET stopped_not_created = CASE
                            WHEN ? > stopped_generation THEN ?
                            WHEN ? = stopped_generation THEN CASE WHEN ? = 1 THEN 1 ELSE stopped_not_created END
                            ELSE stopped_not_created
                        END,
                        stopped_generation = MAX(stopped_generation, ?),
                        updated_at = ?
                    WHERE user_id = ? AND run_id = ? AND branch_id = ?
                    """,
                    (gen, nc, gen, nc, gen, now, row["user_id"], row["run_id"], row["branch_id"]),
                )
                return True

            conn.execute(
                """
                UPDATE acp_linked_operation_receipts
                SET runtime_stopped = ?,
                    resources_destroyed = ?,
                    not_created = 0,
                    runtime_state = 'unknown',
                    state = 'recovery_required',
                    updated_at = ?
                WHERE receipt_id = ?
                """,
                (
                    int(evidence.runtime_stopped),
                    int(evidence.resources_destroyed),
                    now,
                    validated_receipt_id,
                ),
            )
            return False

    def is_session_teardown_verified(
        self,
        session_id: str,
        *,
        operation_id: str | None = None,
    ) -> bool:
        """Verify durable session closure, zero unreleased slots, and optional receipt stop evidence."""
        validated_session_id = _validate_identifier(session_id)
        validated_operation_id = _validate_identifier(operation_id) if operation_id is not None else None
        conn = self._db._get_conn()
        row = conn.execute(
            """
            SELECT 1
            FROM sessions s
            WHERE s.session_id = ?
              AND s.linked_run_id IS NOT NULL
              AND s.status = 'closed'
              AND s.linked_teardown_verified = 1
              AND NOT EXISTS (
                  SELECT 1
                  FROM acp_linked_capacity_reservations r
                  LEFT JOIN acp_linked_operation_receipts o ON o.receipt_id = r.receipt_id
                  WHERE r.runtime_slots > 0
                    AND r.runtime_released = 0
                    AND (
                        r.session_id = s.session_id
                        OR (
                            o.user_id = s.user_id
                            AND o.run_id = s.linked_run_id
                            AND o.branch_id = s.linked_branch_id
                            AND o.generation = s.linked_generation
                        )
                    )
              )
              AND NOT EXISTS (
                  SELECT 1
                  FROM acp_linked_operation_receipts o
                  WHERE (
                      o.session_id = s.session_id
                      OR (
                          o.user_id = s.user_id
                          AND o.run_id = s.linked_run_id
                          AND o.branch_id = s.linked_branch_id
                          AND o.generation = s.linked_generation
                      )
                  )
                    AND (
                        o.state = 'pending'
                        OR (
                            o.kind IN ('create', 'reopen', 'stop')
                            AND (
                                o.state != 'completed'
                                OR o.runtime_state != 'stopped'
                                OR NOT (o.not_created = 1 OR (o.runtime_stopped = 1 AND o.resources_destroyed = 1))
                            )
                        )
                    )
              )
              AND (
                  ? IS NULL
                  OR EXISTS (
                      SELECT 1
                      FROM acp_linked_operation_receipts op
                      WHERE op.receipt_id = ?
                        AND (
                            op.session_id = s.session_id
                            OR (
                                op.user_id = s.user_id
                                AND op.run_id = s.linked_run_id
                                AND op.branch_id = s.linked_branch_id
                                AND op.generation = s.linked_generation
                            )
                        )
                        AND op.kind IN ('create', 'reopen', 'stop')
                        AND op.state = 'completed'
                        AND op.runtime_state = 'stopped'
                        AND (op.not_created = 1 OR (op.runtime_stopped = 1 AND op.resources_destroyed = 1))
                  )
              )
            LIMIT 1
            """,
            (validated_session_id, validated_operation_id, validated_operation_id),
        ).fetchone()
        return row is not None

    def bind_job_key(self, receipt_id: str, job_key: str) -> None:
        """Bind a stable background job key to a receipt without allowing reassignment."""
        validated_receipt_id = _validate_identifier(receipt_id)
        validated_job_key = _validate_identifier(job_key)
        now = _utcnow_iso()
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT job_key FROM acp_linked_operation_receipts WHERE receipt_id = ?",
                (validated_receipt_id,),
            ).fetchone()
            if row is None:
                raise LinkedACPError("operation_not_found")
            if row["job_key"] is not None and row["job_key"] != validated_job_key:
                raise LinkedACPError("idempotency_input_conflict")
            conn.execute(
                "UPDATE acp_linked_operation_receipts SET job_key = ?, updated_at = ? WHERE receipt_id = ?",
                (validated_job_key, now, validated_receipt_id),
            )

    def set_cleanup_handle(self, receipt_id: str, cleanup_handle: str) -> None:
        """Persist a durable cleanup handle on a receipt independent of session rows."""
        validated_receipt_id = _validate_identifier(receipt_id)
        validated_handle = _validate_identifier(cleanup_handle)
        now = _utcnow_iso()
        with self._write_tx() as conn:
            cursor = conn.execute(
                "UPDATE acp_linked_operation_receipts SET cleanup_handle = ?, updated_at = ? WHERE receipt_id = ?",
                (validated_handle, now, validated_receipt_id),
            )
            if cursor.rowcount != 1:
                raise LinkedACPError("operation_not_found")

    def mark_completed(self, receipt_id: str, *, refs_reconciled: bool = False) -> OperationReceipt:
        """Mark a non-recovery receipt completed and optionally record reconciled refs."""
        validated_receipt_id = _validate_identifier(receipt_id)
        now = _utcnow_iso()
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM acp_linked_operation_receipts WHERE receipt_id = ?",
                (validated_receipt_id,),
            ).fetchone()
            if row is None:
                raise LinkedACPError("operation_not_found")
            if row["state"] == "recovery_required":
                raise LinkedACPError("recovery_required")
            if row["kind"] == "stop" and not _is_receipt_stopped(row):
                raise LinkedACPError("stop_evidence_mismatch")
            conn.execute(
                """
                UPDATE acp_linked_operation_receipts
                SET state = 'completed',
                    refs_reconciled = CASE WHEN ? = 1 THEN 1 ELSE refs_reconciled END,
                    completed_at = COALESCE(completed_at, ?),
                    updated_at = ?
                WHERE receipt_id = ?
                """,
                (int(refs_reconciled), now, now, validated_receipt_id),
            )
            updated = conn.execute(
                "SELECT * FROM acp_linked_operation_receipts WHERE receipt_id = ?",
                (validated_receipt_id,),
            ).fetchone()
            if updated is None:
                raise LinkedACPError("operation_not_found")
            return self._row_to_receipt(updated, history_revision=self._history_revision_for_row(conn, updated))

    def mark_recovery_required(self, receipt_id: str) -> OperationReceipt:
        """Transition a receipt to recovery_required after an ambiguous outcome."""
        validated_receipt_id = _validate_identifier(receipt_id)
        now = _utcnow_iso()
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM acp_linked_operation_receipts WHERE receipt_id = ?",
                (validated_receipt_id,),
            ).fetchone()
            if row is None:
                raise LinkedACPError("operation_not_found")
            if row["runtime_state"] == "stopped" or _is_receipt_stopped(row):
                raise LinkedACPError("invalid_operation_claim")
            conn.execute(
                "UPDATE acp_linked_operation_receipts SET state = 'recovery_required', updated_at = ? WHERE receipt_id = ?",
                (now, validated_receipt_id),
            )
            if row["kind"] == "prompt" and row["session_id"] is not None:
                conn.execute(
                    """
                    UPDATE sessions
                    SET linked_history_status = 'unavailable'
                    WHERE session_id = ? AND linked_run_id IS NOT NULL
                    """,
                    (row["session_id"],),
                )
            updated = conn.execute(
                "SELECT * FROM acp_linked_operation_receipts WHERE receipt_id = ?",
                (validated_receipt_id,),
            ).fetchone()
            if updated is None:
                raise LinkedACPError("operation_not_found")
            return self._row_to_receipt(updated, history_revision=self._history_revision_for_row(conn, updated))

    def mark_refs_reconciled(self, receipt_id: str) -> None:
        """Record that external branch references have reconciled to this receipt."""
        validated_receipt_id = _validate_identifier(receipt_id)
        now = _utcnow_iso()
        with self._write_tx() as conn:
            cursor = conn.execute(
                "UPDATE acp_linked_operation_receipts SET refs_reconciled = 1, updated_at = ? WHERE receipt_id = ?",
                (now, validated_receipt_id),
            )
            if cursor.rowcount != 1:
                raise LinkedACPError("operation_not_found")

    def mark_generation_refs_reconciled(self, branch: BranchRef, generation: int) -> int:
        """Mark all non-pending receipts for a verified-stopped branch generation as reconciled."""
        validated_branch = _validate_branch(branch)
        validated_generation = _validate_positive_int(generation)
        now = _utcnow_iso()
        with self._write_tx() as conn:
            gen_rows = conn.execute(
                """
                SELECT kind, state, runtime_state, runtime_stopped, resources_destroyed, not_created
                FROM acp_linked_operation_receipts
                WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
                """,
                (
                    validated_branch.user_id,
                    validated_branch.run_id,
                    validated_branch.branch_id,
                    validated_generation,
                ),
            ).fetchall()
            if not gen_rows:
                return 0
            if any(row["state"] == "pending" for row in gen_rows):
                return 0
            lifecycle_rows = [row for row in gen_rows if row["kind"] in {"create", "reopen", "stop"}]
            if not lifecycle_rows or any(
                row["state"] != "completed" or row["runtime_state"] != "stopped" or not _is_receipt_stopped(row)
                for row in lifecycle_rows
            ):
                return 0
            cursor = conn.execute(
                """
                UPDATE acp_linked_operation_receipts
                SET refs_reconciled = 1, updated_at = ?
                WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
                  AND state IN ('completed', 'recovery_required')
                  AND refs_reconciled = 0
                """,
                (
                    now,
                    validated_branch.user_id,
                    validated_branch.run_id,
                    validated_branch.branch_id,
                    validated_generation,
                ),
            )
            return int(cursor.rowcount)

    def seed_linked_session(
        self,
        *,
        session_id: str,
        user_id: int,
        run_id: str,
        branch_id: str,
        generation: int,
        root_session_id: str | None = None,
        conversation_activity_at: str | None = None,
        history_status: str | None = None,
        history_bytes: int = 0,
        agent_type: str = "custom",
        name: str = "",
        mode: str | None = None,
        needs_bootstrap: bool = False,
    ) -> dict[str, Any]:
        """Atomically insert a linked ACP session row and backfill matching unbound reservations."""
        validated_session_id = _validate_identifier(session_id)
        validated_user_id = _validate_non_negative_int(user_id)
        validated_run_id = _validate_identifier(run_id)
        validated_branch_id = _validate_identifier(branch_id)
        validated_generation = _validate_positive_int(generation)
        validated_root_session_id = (
            _validate_identifier(root_session_id) if root_session_id is not None else None
        )
        if history_status is not None and (
            not isinstance(history_status, str) or history_status not in _VALID_HISTORY_STATUSES
        ):
            raise LinkedACPError("invalid_operation_claim")
        if mode is not None and mode not in {"background", "interactive"}:
            raise LinkedACPError("invalid_operation_claim")
        validated_history_bytes = _validate_non_negative_int(history_bytes)
        validated_agent_type = _validate_identifier(agent_type)
        now = _utcnow_iso()
        activity_anchor = conversation_activity_at if conversation_activity_at is not None else now
        tags_json = json.dumps([f"linked_mode:{mode}"]) if mode is not None else "[]"
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, user_id, agent_type, name, status, cwd,
                    created_at, last_activity_at,
                    tags, mcp_servers,
                    needs_bootstrap, auto_terminate_at_budget,
                    linked_run_id, linked_branch_id, linked_generation,
                    linked_root_session_id, linked_conversation_activity_at,
                    linked_history_status, linked_history_bytes
                ) VALUES (?, ?, ?, ?, 'active', '', ?, ?, ?, '[]', ?, 0, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    validated_session_id,
                    validated_user_id,
                    validated_agent_type,
                    name,
                    now,
                    now,
                    tags_json,
                    int(bool(needs_bootstrap)),
                    validated_run_id,
                    validated_branch_id,
                    validated_generation,
                    validated_root_session_id or validated_session_id,
                    activity_anchor,
                    history_status,
                    validated_history_bytes,
                ),
            )
            conn.execute(
                """
                UPDATE acp_linked_capacity_reservations
                SET session_id = ?, updated_at = ?
                WHERE session_id IS NULL
                  AND EXISTS (
                      SELECT 1
                      FROM acp_linked_operation_receipts o
                      WHERE o.receipt_id = acp_linked_capacity_reservations.receipt_id
                        AND o.user_id = ?
                        AND o.run_id = ?
                        AND o.branch_id = ?
                        AND o.generation = ?
                  )
                """,
                (
                    validated_session_id,
                    now,
                    validated_user_id,
                    validated_run_id,
                    validated_branch_id,
                    validated_generation,
                ),
            )
        seeded = self._db.get_session(validated_session_id)
        assert seeded is not None  # nosec B101
        return seeded

    @staticmethod
    def _compute_capacity_usage(
        conn: sqlite3.Connection,
        user_id: int,
        *,
        exclude_receipt_id: str | None = None,
        exclude_session_id: str | None = None,
    ) -> dict[str, int]:
        """Compute owner and global storage/receipt/runtime usage in one SQLite snapshot."""
        row = conn.execute(
            """
            SELECT
                (SELECT COALESCE(SUM(r.history_bytes), 0)
                 FROM acp_linked_capacity_reservations r
                 WHERE r.user_id = ? AND r.storage_released = 0)
                + (SELECT COALESCE(SUM(MAX(0, s.linked_history_bytes - COALESCE((
                       SELECT SUM(r2.history_bytes)
                       FROM acp_linked_capacity_reservations r2
                       WHERE r2.storage_released = 0
                         AND (
                             r2.session_id = s.session_id
                             OR (
                                 r2.session_id IS NULL
                                 AND EXISTS (
                                     SELECT 1
                                     FROM acp_linked_operation_receipts o2
                                     WHERE o2.receipt_id = r2.receipt_id
                                       AND o2.user_id = s.user_id
                                       AND o2.run_id = s.linked_run_id
                                       AND o2.branch_id = s.linked_branch_id
                                       AND o2.generation = s.linked_generation
                                 )
                             )
                         )
                   ), 0))), 0)
                   FROM sessions s
                   WHERE s.user_id = ? AND s.linked_run_id IS NOT NULL) AS owner_history_bytes,

                (SELECT COALESCE(SUM(r.history_bytes), 0)
                 FROM acp_linked_capacity_reservations r
                 WHERE r.storage_released = 0)
                + (SELECT COALESCE(SUM(MAX(0, s.linked_history_bytes - COALESCE((
                       SELECT SUM(r2.history_bytes)
                       FROM acp_linked_capacity_reservations r2
                       WHERE r2.storage_released = 0
                         AND (
                             r2.session_id = s.session_id
                             OR (
                                 r2.session_id IS NULL
                                 AND EXISTS (
                                     SELECT 1
                                     FROM acp_linked_operation_receipts o2
                                     WHERE o2.receipt_id = r2.receipt_id
                                       AND o2.user_id = s.user_id
                                       AND o2.run_id = s.linked_run_id
                                       AND o2.branch_id = s.linked_branch_id
                                       AND o2.generation = s.linked_generation
                                 )
                             )
                         )
                   ), 0))), 0)
                   FROM sessions s
                   WHERE s.linked_run_id IS NOT NULL) AS global_history_bytes,

                (SELECT COALESCE(SUM(r.copies), 0)
                 FROM acp_linked_capacity_reservations r
                 WHERE r.user_id = ? AND r.storage_released = 0)
                + (SELECT COUNT(*)
                   FROM sessions s
                   WHERE s.user_id = ? AND s.linked_run_id IS NOT NULL
                     AND NOT EXISTS (
                         SELECT 1 FROM acp_linked_capacity_reservations r2
                         WHERE r2.storage_released = 0
                           AND r2.copies > 0
                           AND (
                               r2.session_id = s.session_id
                               OR (
                                   r2.session_id IS NULL
                                   AND EXISTS (
                                       SELECT 1
                                       FROM acp_linked_operation_receipts o2
                                       WHERE o2.receipt_id = r2.receipt_id
                                         AND o2.user_id = s.user_id
                                         AND o2.run_id = s.linked_run_id
                                         AND o2.branch_id = s.linked_branch_id
                                         AND o2.generation = s.linked_generation
                                   )
                               )
                           )
                     )) AS owner_copies,

                (SELECT COALESCE(SUM(r.copies), 0)
                 FROM acp_linked_capacity_reservations r
                 WHERE r.storage_released = 0)
                + (SELECT COUNT(*)
                   FROM sessions s
                   WHERE s.linked_run_id IS NOT NULL
                     AND NOT EXISTS (
                         SELECT 1 FROM acp_linked_capacity_reservations r2
                         WHERE r2.storage_released = 0
                           AND r2.copies > 0
                           AND (
                               r2.session_id = s.session_id
                               OR (
                                   r2.session_id IS NULL
                                   AND EXISTS (
                                       SELECT 1
                                       FROM acp_linked_operation_receipts o2
                                       WHERE o2.receipt_id = r2.receipt_id
                                         AND o2.user_id = s.user_id
                                         AND o2.run_id = s.linked_run_id
                                         AND o2.branch_id = s.linked_branch_id
                                         AND o2.generation = s.linked_generation
                                   )
                               )
                           )
                     )) AS global_copies,

                (SELECT COALESCE(SUM(MAX(gen_actual, gen_reserved)), 0)
                 FROM (
                     SELECT
                         SUM(CASE WHEN ? IS NULL OR o.receipt_id != ? THEN 1 ELSE 0 END) AS gen_actual,
                         COALESCE(SUM(r.receipts), 0) AS gen_reserved
                     FROM acp_linked_operation_receipts o
                     LEFT JOIN acp_linked_capacity_reservations r ON r.receipt_id = o.receipt_id
                     WHERE o.user_id = ?
                     GROUP BY o.user_id, o.run_id, o.branch_id, o.generation
                 )) AS owner_receipts,

                (SELECT COALESCE(SUM(MAX(gen_actual, gen_reserved)), 0)
                 FROM (
                     SELECT
                         SUM(CASE WHEN ? IS NULL OR o.receipt_id != ? THEN 1 ELSE 0 END) AS gen_actual,
                         COALESCE(SUM(r.receipts), 0) AS gen_reserved
                     FROM acp_linked_operation_receipts o
                     LEFT JOIN acp_linked_capacity_reservations r ON r.receipt_id = o.receipt_id
                     GROUP BY o.user_id, o.run_id, o.branch_id, o.generation
                 )) AS global_receipts,

                (SELECT COUNT(*)
                 FROM sessions
                 WHERE user_id = ? AND status = 'active' AND linked_run_id IS NULL)
                + (SELECT COALESCE(SUM(runtime_slots), 0)
                   FROM acp_linked_capacity_reservations
                   WHERE user_id = ? AND runtime_released = 0)
                + (SELECT COUNT(*)
                   FROM sessions s
                   WHERE s.user_id = ? AND s.status = 'active' AND s.linked_run_id IS NOT NULL
                     AND (? IS NULL OR s.session_id != ?)
                     AND NOT EXISTS (
                         SELECT 1 FROM acp_linked_capacity_reservations r
                         WHERE r.runtime_slots > 0
                           AND r.runtime_released = 0
                           AND (
                               r.session_id = s.session_id
                               OR (
                                   r.session_id IS NULL
                                   AND EXISTS (
                                       SELECT 1
                                       FROM acp_linked_operation_receipts o
                                       WHERE o.receipt_id = r.receipt_id
                                         AND o.user_id = s.user_id
                                         AND o.run_id = s.linked_run_id
                                         AND o.branch_id = s.linked_branch_id
                                         AND o.generation = s.linked_generation
                                   )
                               )
                           )
                     )) AS owner_runtime_slots,

                (SELECT COUNT(*)
                 FROM sessions
                 WHERE status = 'active' AND linked_run_id IS NULL)
                + (SELECT COALESCE(SUM(runtime_slots), 0)
                   FROM acp_linked_capacity_reservations
                   WHERE runtime_released = 0)
                + (SELECT COUNT(*)
                   FROM sessions s
                   WHERE s.status = 'active' AND s.linked_run_id IS NOT NULL
                     AND (? IS NULL OR s.session_id != ?)
                     AND NOT EXISTS (
                         SELECT 1 FROM acp_linked_capacity_reservations r
                         WHERE r.runtime_slots > 0
                           AND r.runtime_released = 0
                           AND (
                               r.session_id = s.session_id
                               OR (
                                   r.session_id IS NULL
                                   AND EXISTS (
                                       SELECT 1
                                       FROM acp_linked_operation_receipts o
                                       WHERE o.receipt_id = r.receipt_id
                                         AND o.user_id = s.user_id
                                         AND o.run_id = s.linked_run_id
                                         AND o.branch_id = s.linked_branch_id
                                         AND o.generation = s.linked_generation
                                   )
                               )
                           )
                     )) AS global_runtime_slots
            """,
            (
                user_id,
                user_id,
                user_id,
                user_id,
                exclude_receipt_id,
                exclude_receipt_id,
                user_id,
                exclude_receipt_id,
                exclude_receipt_id,
                user_id,
                user_id,
                user_id,
                exclude_session_id,
                exclude_session_id,
                exclude_session_id,
                exclude_session_id,
            ),
        ).fetchone()
        assert row is not None  # nosec B101
        return {
            "owner_history_bytes": int(row["owner_history_bytes"]),
            "global_history_bytes": int(row["global_history_bytes"]),
            "owner_copies": int(row["owner_copies"]),
            "global_copies": int(row["global_copies"]),
            "owner_receipts": int(row["owner_receipts"]),
            "global_receipts": int(row["global_receipts"]),
            "owner_runtime_slots": int(row["owner_runtime_slots"]),
            "global_runtime_slots": int(row["global_runtime_slots"]),
        }

    def capacity_usage(self, user_id: int) -> dict[str, int]:
        """Return consistent owner and global linked ACP capacity usage counts."""
        validated_user_id = _validate_non_negative_int(user_id)
        conn = self._db._get_conn()
        return self._compute_capacity_usage(conn, validated_user_id)

    def reserve_capacity(
        self,
        receipt_id: str,
        history_bytes: int,
        copies: int,
        receipts: int,
        runtime_slots: int,
        limits: LinkedCapacityLimits,
    ) -> None:
        """Atomically reserve finite owner/global storage, receipt, and runtime capacity."""
        validated_receipt_id = _validate_identifier(receipt_id)
        req_bytes = _validate_non_negative_int(history_bytes)
        req_copies = _validate_non_negative_int(copies)
        req_receipts = _validate_non_negative_int(receipts)
        req_slots = _validate_non_negative_int(runtime_slots)
        if limits is None:
            raise LinkedACPError("runtime_unavailable")
        if not isinstance(limits, LinkedCapacityLimits):
            raise ValueError("limits must be a LinkedCapacityLimits instance")

        now = _utcnow_iso()
        with self._write_tx() as conn:
            rcpt = conn.execute(
                "SELECT * FROM acp_linked_operation_receipts WHERE receipt_id = ?",
                (validated_receipt_id,),
            ).fetchone()
            if rcpt is None:
                raise LinkedACPError("operation_not_found")
            if rcpt["state"] == "recovery_required":
                raise LinkedACPError("recovery_required")
            is_fast_stopped_stop = (
                rcpt["kind"] == "stop"
                and rcpt["state"] == "completed"
                and rcpt["runtime_state"] == "stopped"
                and _is_receipt_stopped(rcpt)
            )
            if _is_receipt_stopped(rcpt) or rcpt["runtime_state"] == "stopped":
                if not (is_fast_stopped_stop and req_bytes == 0 and req_copies == 0 and req_slots == 0):
                    raise LinkedACPError("invalid_operation_claim")

            existing = conn.execute(
                """
                SELECT history_bytes, copies, receipts, runtime_slots
                FROM acp_linked_capacity_reservations
                WHERE receipt_id = ?
                """,
                (validated_receipt_id,),
            ).fetchone()
            if existing is not None:
                existing_tuple = (
                    int(existing["history_bytes"]),
                    int(existing["copies"]),
                    int(existing["receipts"]),
                    int(existing["runtime_slots"]),
                )
                if existing_tuple == (req_bytes, req_copies, req_receipts, req_slots):
                    return
                raise LinkedACPError("idempotency_input_conflict")

            exclude_session = rcpt["session_id"] if (req_slots > 0 and rcpt["kind"] in {"create", "reopen"}) else None
            usage = self._compute_capacity_usage(
                conn,
                int(rcpt["user_id"]),
                exclude_receipt_id=validated_receipt_id,
                exclude_session_id=exclude_session,
            )
            if (
                usage["owner_history_bytes"] + req_bytes > limits.owner_history_bytes
                or usage["global_history_bytes"] + req_bytes > limits.global_history_bytes
                or usage["owner_copies"] + req_copies > limits.owner_copies
                or usage["global_copies"] + req_copies > limits.global_copies
                or usage["owner_receipts"] + req_receipts > limits.owner_receipts
                or usage["global_receipts"] + req_receipts > limits.global_receipts
            ):
                raise LinkedACPError("retention_capacity_exceeded")
            if (
                usage["owner_runtime_slots"] + req_slots > limits.owner_runtime_slots
                or usage["global_runtime_slots"] + req_slots > limits.global_runtime_slots
            ):
                raise LinkedACPError("runtime_capacity_exceeded")

            released_flag = 1 if is_fast_stopped_stop else 0
            conn.execute(
                """
                INSERT INTO acp_linked_capacity_reservations (
                    receipt_id, user_id, session_id,
                    history_bytes, copies, receipts, runtime_slots,
                    runtime_released, storage_released, replay_window_seconds,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    validated_receipt_id,
                    int(rcpt["user_id"]),
                    rcpt["session_id"],
                    req_bytes,
                    req_copies,
                    req_receipts,
                    req_slots,
                    released_flag,
                    released_flag,
                    limits.receipt_replay_seconds,
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                UPDATE acp_linked_branch_fences
                SET stopped_replay_window_seconds = MAX(COALESCE(stopped_replay_window_seconds, 0), ?),
                    updated_at = ?
                WHERE user_id = ? AND run_id = ? AND branch_id = ?
                """,
                (
                    limits.receipt_replay_seconds,
                    now,
                    int(rcpt["user_id"]),
                    rcpt["run_id"],
                    rcpt["branch_id"],
                ),
            )

    def reconcile_accounting(self) -> dict[str, int]:
        """Reconcile reservation session links on reopen without releasing unverified slots."""
        now = _utcnow_iso()
        with self._write_tx() as conn:
            cursor = conn.execute(
                """
                UPDATE acp_linked_capacity_reservations
                SET session_id = (
                        SELECT o.session_id
                        FROM acp_linked_operation_receipts o
                        WHERE o.receipt_id = acp_linked_capacity_reservations.receipt_id
                    ),
                    updated_at = ?
                WHERE session_id IS NULL
                  AND EXISTS (
                      SELECT 1
                      FROM acp_linked_operation_receipts o
                      WHERE o.receipt_id = acp_linked_capacity_reservations.receipt_id
                        AND o.session_id IS NOT NULL
                  )
                """,
                (now,),
            )
            cursor_sessions = conn.execute(
                """
                UPDATE acp_linked_capacity_reservations
                SET session_id = (
                        SELECT s.session_id
                        FROM acp_linked_operation_receipts o
                        JOIN sessions s
                          ON s.linked_run_id IS NOT NULL
                         AND s.user_id = o.user_id
                         AND s.linked_run_id = o.run_id
                         AND s.linked_branch_id = o.branch_id
                         AND s.linked_generation = o.generation
                        WHERE o.receipt_id = acp_linked_capacity_reservations.receipt_id
                          AND o.session_id IS NULL
                        ORDER BY s.created_at DESC, s.session_id DESC
                        LIMIT 1
                    ),
                    updated_at = ?
                WHERE session_id IS NULL
                  AND EXISTS (
                      SELECT 1
                      FROM acp_linked_operation_receipts o
                      JOIN sessions s
                        ON s.linked_run_id IS NOT NULL
                       AND s.user_id = o.user_id
                       AND s.linked_run_id = o.run_id
                       AND s.linked_branch_id = o.branch_id
                       AND s.linked_generation = o.generation
                      WHERE o.receipt_id = acp_linked_capacity_reservations.receipt_id
                        AND o.session_id IS NULL
                  )
                """,
                (now,),
            )
            counts = conn.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM acp_linked_capacity_reservations
                     WHERE runtime_released = 0 AND runtime_slots > 0) AS unreleased_runtime,
                    (SELECT COUNT(*) FROM acp_linked_capacity_reservations
                     WHERE storage_released = 0 AND (history_bytes > 0 OR copies > 0)) AS unreleased_storage,
                    (SELECT COUNT(*) FROM acp_linked_operation_receipts
                     WHERE state = 'pending') AS pending_receipts,
                    (SELECT COUNT(*) FROM acp_linked_operation_receipts
                     WHERE state = 'recovery_required') AS recovery_receipts
                """
            ).fetchone()
            global_usage = self._compute_capacity_usage(conn, 0)
        assert counts is not None  # nosec B101
        return {
            "active_runtime_slots": global_usage["global_runtime_slots"],
            "unreleased_runtime_reservations": int(counts["unreleased_runtime"]),
            "unreleased_storage_reservations": int(counts["unreleased_storage"]),
            "pending_receipts": int(counts["pending_receipts"]),
            "recovery_required_receipts": int(counts["recovery_receipts"]),
            "history_bytes": global_usage["global_history_bytes"],
            "copies": global_usage["global_copies"],
            "receipts": global_usage["global_receipts"],
            "linked_reservations_reconciled": int(cursor.rowcount) + int(cursor_sessions.rowcount),
        }

    def record_stop_intent(
        self,
        session_id: str,
        reason: str,
        *,
        now: datetime | None = None,
    ) -> bool:
        """Durably record stop intent for a linked session without releasing its runtime slot."""
        validated_session_id = _validate_identifier(session_id)
        validated_reason = _validate_identifier(reason)
        now_iso = _normalize_utc(now).isoformat() if now is not None else _utcnow_iso()
        with self._write_tx() as conn:
            return ACPSessionsDB._mark_linked_stop_intent(conn, validated_session_id, validated_reason, now_iso)

    def mark_capture_overflow(self, receipt_id: str, session_id: str) -> None:
        """Mark overflowed linked history unavailable and record stop intent while keeping slot reserved."""
        validated_receipt_id = _validate_identifier(receipt_id)
        validated_session_id = _validate_identifier(session_id)
        now = _utcnow_iso()
        with self._write_tx() as conn:
            rcpt = conn.execute(
                "SELECT * FROM acp_linked_operation_receipts WHERE receipt_id = ?",
                (validated_receipt_id,),
            ).fetchone()
            if rcpt is None:
                raise LinkedACPError("operation_not_found")
            sess = conn.execute(
                """
                SELECT session_id, user_id, linked_run_id, linked_branch_id, linked_generation
                FROM sessions
                WHERE session_id = ? AND linked_run_id IS NOT NULL
                """,
                (validated_session_id,),
            ).fetchone()
            if sess is None:
                raise LinkedACPError("operation_not_found")
            if (rcpt["session_id"] is not None and rcpt["session_id"] != validated_session_id) or (
                sess["user_id"],
                sess["linked_run_id"],
                sess["linked_branch_id"],
                sess["linked_generation"],
            ) != (rcpt["user_id"], rcpt["run_id"], rcpt["branch_id"], rcpt["generation"]):
                raise LinkedACPError("stop_evidence_mismatch")
            conn.execute(
                """
                UPDATE sessions
                SET linked_history_status = 'unavailable',
                    linked_stop_intent_at = COALESCE(linked_stop_intent_at, ?),
                    linked_stop_reason = COALESCE(linked_stop_reason, 'capture_overflow')
                WHERE session_id = ? AND linked_run_id IS NOT NULL
                """,
                (now, validated_session_id),
            )
            conn.execute(
                """
                UPDATE acp_linked_operation_receipts
                SET runtime_state = 'stopping', updated_at = ?
                WHERE runtime_state IN ('creating', 'active')
                  AND kind IN ('create', 'reopen')
                  AND (
                      session_id = ?
                      OR (user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?)
                  )
                """,
                (
                    now,
                    validated_session_id,
                    rcpt["user_id"],
                    rcpt["run_id"],
                    rcpt["branch_id"],
                    rcpt["generation"],
                ),
            )

    def reclaim_history(
        self,
        now: datetime,
        reconciled_heads: set[str],
        *,
        retention_days: int = 30,
        batch_limit: int = 100,
    ) -> int:
        """Reclaim only verified-stopped, superseded or age-expired linked history rows."""
        if not _is_exact_int(retention_days):
            raise ValueError("retention_days must be an exact integer")
        if not _is_exact_int(batch_limit):
            raise ValueError("batch_limit must be an exact integer")
        if batch_limit <= 0:
            return 0
        now_utc = _normalize_utc(now)
        now_iso = now_utc.isoformat()
        cutoff = now_utc - timedelta(days=retention_days) if retention_days >= 0 else None
        head_set = set(reconciled_heads)
        reclaimed = 0

        with self._write_tx() as conn:
            candidates = conn.execute(
                """
                SELECT session_id, user_id, status, linked_run_id, linked_branch_id, linked_generation,
                       linked_teardown_verified, linked_conversation_activity_at, created_at
                FROM sessions
                WHERE linked_run_id IS NOT NULL
                ORDER BY COALESCE(NULLIF(TRIM(linked_conversation_activity_at), ''), created_at) ASC,
                         session_id ASC
                """
            ).fetchall()
            for sess in candidates:
                if reclaimed >= batch_limit:
                    break
                sid = str(sess["session_id"])
                if sid in head_set:
                    if cutoff is None:
                        continue
                    anchor = parse_iso_utc(
                        _linked_retention_anchor_raw(sess["linked_conversation_activity_at"], sess["created_at"])
                    )
                    if anchor is None or anchor > cutoff:
                        continue

                unreleased = conn.execute(
                    """
                    SELECT 1
                    FROM acp_linked_capacity_reservations r
                    LEFT JOIN acp_linked_operation_receipts o ON o.receipt_id = r.receipt_id
                    WHERE r.runtime_slots > 0
                      AND r.runtime_released = 0
                      AND (
                          r.session_id = ?
                          OR (o.user_id = ? AND o.run_id = ? AND o.branch_id = ? AND o.generation = ?)
                      )
                    LIMIT 1
                    """,
                    (
                        sid,
                        sess["user_id"],
                        sess["linked_run_id"],
                        sess["linked_branch_id"],
                        sess["linked_generation"],
                    ),
                ).fetchone()
                if unreleased is not None:
                    continue

                gen_receipts = conn.execute(
                    """
                    SELECT kind, state, runtime_state, runtime_stopped,
                           resources_destroyed, not_created, refs_reconciled
                    FROM acp_linked_operation_receipts
                    WHERE session_id = ?
                       OR (user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?)
                    """,
                    (
                        sid,
                        sess["user_id"],
                        sess["linked_run_id"],
                        sess["linked_branch_id"],
                        sess["linked_generation"],
                    ),
                ).fetchall()
                if gen_receipts:
                    if any(r["state"] == "pending" for r in gen_receipts):
                        continue
                    if any(int(r["refs_reconciled"]) != 1 for r in gen_receipts):
                        continue
                    lifecycle_receipts = [r for r in gen_receipts if r["kind"] in {"create", "reopen", "stop"}]
                    if not lifecycle_receipts:
                        continue
                    if any(
                        r["state"] != "completed" or r["runtime_state"] != "stopped" or not _is_receipt_stopped(r)
                        for r in lifecycle_receipts
                    ):
                        continue
                if not bool(sess["linked_teardown_verified"]) or sess["status"] != "closed":
                    continue

                conn.execute(
                    """
                    UPDATE acp_linked_capacity_reservations
                    SET storage_released = 1, updated_at = ?
                    WHERE session_id = ?
                       OR receipt_id IN (
                           SELECT receipt_id
                           FROM acp_linked_operation_receipts
                           WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
                       )
                    """,
                    (
                        now_iso,
                        sid,
                        sess["user_id"],
                        sess["linked_run_id"],
                        sess["linked_branch_id"],
                        sess["linked_generation"],
                    ),
                )
                conn.execute("DELETE FROM sessions WHERE session_id = ?", (sid,))
                reclaimed += 1
        return reclaimed

    def reclaim_completed_receipts(
        self,
        now: datetime,
        *,
        receipt_replay_seconds: int | None = None,
        batch_limit: int = 100,
    ) -> int:
        """Reclaim terminal, teardown-verified, reconciled receipts past their replay window."""
        if receipt_replay_seconds is not None and (
            not _is_exact_int(receipt_replay_seconds) or receipt_replay_seconds < 1
        ):
            raise ValueError("receipt_replay_seconds must be a positive exact integer")
        if not _is_exact_int(batch_limit):
            raise ValueError("batch_limit must be an exact integer")
        if batch_limit <= 0:
            return 0
        now_utc = _normalize_utc(now)
        reclaimed = 0

        with self._write_tx() as conn:
            candidates = conn.execute(
                """
                SELECT *
                FROM acp_linked_operation_receipts
                WHERE state = 'completed'
                  AND refs_reconciled = 1
                  AND completed_at IS NOT NULL
                ORDER BY CASE WHEN kind = 'prompt' THEN 0 WHEN kind = 'stop' THEN 1 ELSE 2 END ASC,
                         completed_at ASC,
                         receipt_id ASC
                """
            ).fetchall()
            for rcpt in candidates:
                if reclaimed >= batch_limit:
                    break
                rid = str(rcpt["receipt_id"])
                res = conn.execute(
                    "SELECT * FROM acp_linked_capacity_reservations WHERE receipt_id = ?",
                    (rid,),
                ).fetchone()
                if res is not None and int(res["runtime_slots"]) > 0 and not int(res["runtime_released"]):
                    continue

                if res is not None and res["replay_window_seconds"] is not None:
                    stored_window: int | None = int(res["replay_window_seconds"])
                else:
                    gen_window_row = conn.execute(
                        """
                        SELECT MAX(r.replay_window_seconds)
                        FROM acp_linked_capacity_reservations r
                        JOIN acp_linked_operation_receipts o ON o.receipt_id = r.receipt_id
                        WHERE o.user_id = ? AND o.run_id = ? AND o.branch_id = ? AND o.generation = ?
                          AND r.replay_window_seconds IS NOT NULL
                        """,
                        (rcpt["user_id"], rcpt["run_id"], rcpt["branch_id"], rcpt["generation"]),
                    ).fetchone()
                    stored_window = (
                        int(gen_window_row[0])
                        if (gen_window_row is not None and gen_window_row[0] is not None)
                        else None
                    )
                    if stored_window is None and rcpt["kind"] == "stop":
                        fence_win = conn.execute(
                            """
                            SELECT stopped_generation, stopped_replay_window_seconds
                            FROM acp_linked_branch_fences
                            WHERE user_id = ? AND run_id = ? AND branch_id = ?
                            """,
                            (rcpt["user_id"], rcpt["run_id"], rcpt["branch_id"]),
                        ).fetchone()
                        if (
                            fence_win is not None
                            and int(fence_win["stopped_generation"]) >= int(rcpt["generation"])
                            and fence_win["stopped_replay_window_seconds"] is not None
                        ):
                            stored_window = int(fence_win["stopped_replay_window_seconds"])
                if stored_window is not None and receipt_replay_seconds is not None:
                    window_seconds = max(stored_window, receipt_replay_seconds)
                elif stored_window is not None:
                    window_seconds = stored_window
                elif receipt_replay_seconds is not None:
                    window_seconds = receipt_replay_seconds
                else:
                    continue

                completed_at = parse_iso_utc(rcpt["completed_at"])
                if completed_at is None or completed_at + timedelta(seconds=window_seconds) > now_utc:
                    continue

                gen_rows = conn.execute(
                    """
                    SELECT receipt_id, kind, state, runtime_state,
                           runtime_stopped, resources_destroyed, not_created, refs_reconciled
                    FROM acp_linked_operation_receipts
                    WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
                    """,
                    (rcpt["user_id"], rcpt["run_id"], rcpt["branch_id"], rcpt["generation"]),
                ).fetchall()
                if any(g["state"] != "completed" or int(g["refs_reconciled"]) != 1 for g in gen_rows):
                    continue
                lifecycle_rows = [g for g in gen_rows if g["kind"] in {"create", "reopen", "stop"}]
                if not lifecycle_rows or any(
                    g["runtime_state"] != "stopped" or not _is_receipt_stopped(g) for g in lifecycle_rows
                ):
                    continue

                if rcpt["kind"] == "stop" and any(g["kind"] == "prompt" for g in gen_rows):
                    continue
                if rcpt["kind"] in {"create", "reopen"} and any(g["kind"] in {"prompt", "stop"} for g in gen_rows):
                    continue

                unreleased_gen = conn.execute(
                    """
                    SELECT 1
                    FROM acp_linked_capacity_reservations r
                    JOIN acp_linked_operation_receipts o ON o.receipt_id = r.receipt_id
                    WHERE o.user_id = ? AND o.run_id = ? AND o.branch_id = ? AND o.generation = ?
                      AND r.runtime_slots > 0 AND r.runtime_released = 0
                    LIMIT 1
                    """,
                    (rcpt["user_id"], rcpt["run_id"], rcpt["branch_id"], rcpt["generation"]),
                ).fetchone()
                if unreleased_gen is not None:
                    continue

                res_session_id = res["session_id"] if res is not None else None
                matching_sessions = conn.execute(
                    """
                    SELECT session_id, status, linked_teardown_verified
                    FROM sessions
                    WHERE linked_run_id IS NOT NULL
                      AND (
                          (? IS NOT NULL AND session_id = ?)
                          OR (? IS NOT NULL AND session_id = ?)
                          OR (user_id = ? AND linked_run_id = ? AND linked_branch_id = ? AND linked_generation = ?)
                      )
                    """,
                    (
                        res_session_id,
                        res_session_id,
                        rcpt["session_id"],
                        rcpt["session_id"],
                        rcpt["user_id"],
                        rcpt["run_id"],
                        rcpt["branch_id"],
                        rcpt["generation"],
                    ),
                ).fetchall()

                if any(not bool(s["linked_teardown_verified"]) or s["status"] != "closed" for s in matching_sessions):
                    continue

                if res is not None:
                    needs_storage_transfer = not int(res["storage_released"]) and (
                        int(res["history_bytes"]) > 0 or int(res["copies"]) > 0
                    )
                    if needs_storage_transfer:
                        if not matching_sessions:
                            continue
                        for target_sess in matching_sessions:
                            total_reserved = conn.execute(
                                """
                                SELECT COALESCE(SUM(r2.history_bytes), 0)
                                FROM acp_linked_capacity_reservations r2
                                LEFT JOIN acp_linked_operation_receipts o2 ON o2.receipt_id = r2.receipt_id
                                WHERE r2.storage_released = 0
                                  AND (
                                      r2.session_id = ?
                                      OR (o2.user_id = ? AND o2.run_id = ? AND o2.branch_id = ? AND o2.generation = ?)
                                  )
                                """,
                                (
                                    target_sess["session_id"],
                                    rcpt["user_id"],
                                    rcpt["run_id"],
                                    rcpt["branch_id"],
                                    rcpt["generation"],
                                ),
                            ).fetchone()[0]
                            conn.execute(
                                """
                                UPDATE sessions
                                SET linked_history_bytes = MAX(linked_history_bytes, ?)
                                WHERE session_id = ? AND linked_run_id IS NOT NULL
                                """,
                                (int(total_reserved), target_sess["session_id"]),
                            )
                    conn.execute("DELETE FROM acp_linked_capacity_reservations WHERE receipt_id = ?", (rid,))
                conn.execute(
                    """
                    UPDATE acp_linked_branch_fences
                    SET stopped_replay_window_seconds = MAX(COALESCE(stopped_replay_window_seconds, 0), ?),
                        updated_at = ?
                    WHERE user_id = ? AND run_id = ? AND branch_id = ?
                    """,
                    (window_seconds, now_utc.isoformat(), rcpt["user_id"], rcpt["run_id"], rcpt["branch_id"]),
                )
                conn.execute("DELETE FROM acp_linked_operation_receipts WHERE receipt_id = ?", (rid,))
                reclaimed += 1
        return reclaimed

    @staticmethod
    def _parse_linked_mode(tags: object) -> str:
        """Derive linked mode from stored session tags, defaulting fail-closed to background."""
        parsed: Any = tags
        if isinstance(tags, str):
            try:
                parsed = json.loads(tags)
            except (TypeError, ValueError):
                return "background"
        if isinstance(parsed, list) and "linked_mode:interactive" in parsed:
            return "interactive"
        return "background"

    @staticmethod
    def _check_history_not_expired_seconds(
        row: sqlite3.Row | dict[str, Any],
        *,
        now: datetime,
        retention_seconds: int,
    ) -> str:
        """Return the inherited activity anchor or raise history_expired when past retention."""
        anchor_str, expired = _linked_anchor_expired_seconds(
            row["linked_conversation_activity_at"],
            row["created_at"],
            now=now,
            retention_seconds=retention_seconds,
        )
        if expired:
            raise LinkedACPError("history_expired")
        return anchor_str

    @classmethod
    def _check_history_not_expired(
        cls,
        row: sqlite3.Row | dict[str, Any],
        *,
        now: datetime,
        retention_days: int,
    ) -> str:
        """Return the inherited activity anchor or raise history_expired when past retention_days."""
        retention_seconds = retention_days * 86400 if retention_days >= 0 else -1
        return cls._check_history_not_expired_seconds(row, now=now, retention_seconds=retention_seconds)

    def has_macro_origin(self, session_id: str) -> bool:
        """Return True when session_id or any ancestor in its lineage originates from a macro run."""
        if not isinstance(session_id, str) or not session_id.strip():
            return False
        conn = self._db._get_conn()
        return ACPSessionsDB._has_macro_origin_in_conn(conn, session_id)

    def get_session_owner_id(self, session_id: str) -> int | None:
        """Return the durable owner user_id for session_id, or None when absent."""
        validated_session_id = _validate_identifier(session_id)
        conn = self._db._get_conn()
        row = conn.execute("SELECT user_id FROM sessions WHERE session_id = ?", (validated_session_id,)).fetchone()
        return int(row["user_id"]) if row is not None else None

    def get_linked_session(self, session_id: str) -> dict[str, Any] | None:
        """Return a linked ACP session dict with parsed bool/mode fields, or None if unlinked/missing."""
        validated_session_id = _validate_identifier(session_id)
        conn = self._db._get_conn()
        row = conn.execute(
            "SELECT * FROM sessions WHERE session_id = ? AND linked_run_id IS NOT NULL",
            (validated_session_id,),
        ).fetchone()
        if row is None:
            return None
        data = self._db._row_to_dict(row)
        data["linked_mode"] = self._parse_linked_mode(data.get("tags"))
        return data

    def get_operation_for_session(
        self,
        user_id: int,
        session_id: str,
        generation: int,
        key: str,
        kind: str,
    ) -> OperationReceipt | None:
        """Fetch a receipt strictly bound to owner, session, generation, key, and kind."""
        validated_user_id = _validate_non_negative_int(user_id)
        validated_session_id = _validate_identifier(session_id)
        validated_generation = _validate_positive_int(generation)
        validated_key = _validate_identifier(key)
        if not isinstance(kind, str) or kind not in _VALID_OPERATION_KINDS:
            raise LinkedACPError("invalid_operation_claim")
        conn = self._db._get_conn()
        row = conn.execute(
            """
            SELECT *
            FROM acp_linked_operation_receipts
            WHERE user_id = ? AND session_id = ? AND generation = ? AND kind = ? AND idempotency_key = ?
            """,
            (validated_user_id, validated_session_id, validated_generation, kind, validated_key),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_receipt(row, history_revision=self._history_revision_for_row(conn, row))

    def get_linked_runtime_binding(self, session_id: str, generation: int) -> dict[str, Any] | None:
        """Return the highest-epoch create/reopen binding for one linked session generation."""
        validated_session_id = _validate_identifier(session_id)
        validated_generation = _validate_positive_int(generation)
        conn = self._db._get_conn()
        row = conn.execute(
            """
            SELECT receipt_id, user_id, run_id, branch_id, owner_id, epoch,
                   cleanup_handle, runtime_state, state
            FROM acp_linked_operation_receipts
            WHERE session_id = ? AND generation = ? AND kind IN ('create', 'reopen')
            ORDER BY CASE WHEN epoch IS NULL THEN 1 ELSE 0 END ASC,
                     epoch DESC,
                     updated_at DESC
            LIMIT 1
            """,
            (validated_session_id, validated_generation),
        ).fetchone()
        if row is None:
            return None
        return {
            "receipt_id": str(row["receipt_id"]),
            "branch": BranchRef(
                user_id=int(row["user_id"]),
                run_id=str(row["run_id"]),
                branch_id=str(row["branch_id"]),
            ),
            "owner_id": str(row["owner_id"]) if row["owner_id"] is not None else None,
            "epoch": int(row["epoch"]) if row["epoch"] is not None else None,
            "cleanup_handle": str(row["cleanup_handle"]) if row["cleanup_handle"] is not None else None,
            "runtime_state": str(row["runtime_state"]),
            "state": str(row["state"]),
        }

    def get_session_reconcile_receipt_id(self, session_id: str, generation: int) -> str | None:
        """Return the preferred unresolved stop/create receipt ID for reconciling a session."""
        validated_session_id = _validate_identifier(session_id)
        validated_generation = _validate_positive_int(generation)
        conn = self._db._get_conn()
        row = conn.execute(
            """
            SELECT o.receipt_id
            FROM acp_linked_operation_receipts o
            WHERE o.generation = ?
              AND o.kind IN ('stop', 'create', 'reopen')
              AND (
                  o.session_id = ?
                  OR (
                      o.session_id IS NULL
                      AND EXISTS (
                          SELECT 1
                          FROM sessions s
                          WHERE s.session_id = ?
                            AND s.linked_run_id IS NOT NULL
                            AND s.user_id = o.user_id
                            AND s.linked_run_id = o.run_id
                            AND s.linked_branch_id = o.branch_id
                            AND s.linked_generation = o.generation
                      )
                  )
              )
            ORDER BY CASE WHEN o.state = 'recovery_required' THEN 0 WHEN o.kind = 'stop' THEN 1 ELSE 2 END ASC,
                     o.updated_at DESC
            LIMIT 1
            """,
            (validated_generation, validated_session_id, validated_session_id),
        ).fetchone()
        return str(row["receipt_id"]) if row is not None else None

    def has_inflight_prompt(self, branch: BranchRef, generation: int) -> bool:
        """Return True when a prompt receipt for this generation is pending or recovery_required."""
        validated_branch = _validate_branch(branch)
        validated_generation = _validate_positive_int(generation)
        conn = self._db._get_conn()
        row = conn.execute(
            """
            SELECT 1
            FROM acp_linked_operation_receipts
            WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
              AND kind = 'prompt' AND state IN ('pending', 'recovery_required')
            LIMIT 1
            """,
            (validated_branch.user_id, validated_branch.run_id, validated_branch.branch_id, validated_generation),
        ).fetchone()
        return row is not None

    def delete_undispatched_prompt_receipt(self, receipt_id: str) -> bool:
        """Remove a pending prompt receipt strictly before owner binding or dispatch."""
        validated_receipt_id = _validate_identifier(receipt_id)
        with self._write_tx() as conn:
            row = conn.execute(
                """
                SELECT kind, state, owner_id, epoch
                FROM acp_linked_operation_receipts
                WHERE receipt_id = ?
                """,
                (validated_receipt_id,),
            ).fetchone()
            if (
                row is None
                or row["kind"] != "prompt"
                or row["state"] != "pending"
                or row["owner_id"] is not None
                or row["epoch"] is not None
            ):
                return False
            conn.execute(
                "DELETE FROM acp_linked_capacity_reservations WHERE receipt_id = ?",
                (validated_receipt_id,),
            )
            cursor = conn.execute(
                "DELETE FROM acp_linked_operation_receipts WHERE receipt_id = ?",
                (validated_receipt_id,),
            )
            return cursor.rowcount == 1

    def get_seeded_linked_session_id(
        self,
        user_id: int,
        run_id: str,
        branch_id: str,
        generation: int,
    ) -> str | None:
        """Look up a seeded linked session ID by branch coordinates and generation."""
        validated_user_id = _validate_non_negative_int(user_id)
        validated_run_id = _validate_identifier(run_id)
        validated_branch_id = _validate_identifier(branch_id)
        validated_generation = _validate_positive_int(generation)
        conn = self._db._get_conn()
        row = conn.execute(
            """
            SELECT session_id
            FROM sessions
            WHERE linked_run_id IS NOT NULL
              AND user_id = ? AND linked_run_id = ? AND linked_branch_id = ? AND linked_generation = ?
            ORDER BY created_at DESC, session_id DESC
            LIMIT 1
            """,
            (validated_user_id, validated_run_id, validated_branch_id, validated_generation),
        ).fetchone()
        return str(row["session_id"]) if row is not None else None

    def delete_uncreated_recovery_linked_copy(self, receipt_id: str, session_id: str) -> bool:
        """Delete a seeded scratch copy when recovery proves an unbound create/reopen never launched."""
        validated_receipt_id = _validate_identifier(receipt_id)
        validated_session_id = _validate_identifier(session_id)
        with self._write_tx() as conn:
            rcpt = conn.execute(
                """
                SELECT user_id, run_id, branch_id, generation, kind, state, session_id
                FROM acp_linked_operation_receipts
                WHERE receipt_id = ?
                """,
                (validated_receipt_id,),
            ).fetchone()
            if (
                rcpt is None
                or rcpt["kind"] not in {"create", "reopen"}
                or rcpt["state"] not in {"pending", "recovery_required"}
                or rcpt["session_id"] is not None
            ):
                return False
            has_prompt_or_bound = conn.execute(
                """
                SELECT 1
                FROM acp_linked_operation_receipts
                WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
                  AND (kind = 'prompt' OR session_id IS NOT NULL)
                LIMIT 1
                """,
                (rcpt["user_id"], rcpt["run_id"], rcpt["branch_id"], rcpt["generation"]),
            ).fetchone()
            if has_prompt_or_bound is not None:
                return False
            sess = conn.execute(
                """
                SELECT 1
                FROM sessions
                WHERE session_id = ? AND user_id = ? AND linked_run_id = ?
                  AND linked_branch_id = ? AND linked_generation = ?
                LIMIT 1
                """,
                (
                    validated_session_id,
                    rcpt["user_id"],
                    rcpt["run_id"],
                    rcpt["branch_id"],
                    rcpt["generation"],
                ),
            ).fetchone()
            if sess is None:
                return False
            conn.execute(
                "UPDATE acp_linked_capacity_reservations SET session_id = NULL WHERE session_id = ?",
                (validated_session_id,),
            )
            conn.execute("DELETE FROM session_messages WHERE session_id = ?", (validated_session_id,))
            cursor = conn.execute(
                """
                DELETE FROM sessions
                WHERE session_id = ? AND user_id = ? AND linked_run_id = ?
                  AND linked_branch_id = ? AND linked_generation = ?
                """,
                (
                    validated_session_id,
                    rcpt["user_id"],
                    rcpt["run_id"],
                    rcpt["branch_id"],
                    rcpt["generation"],
                ),
            )
            return cursor.rowcount == 1

    def delete_unlaunched_linked_copy(
        self,
        session_id: str,
        branch: BranchRef,
        generation: int,
    ) -> bool:
        """Delete a scratch prefix copy only when no receipt bound a runtime for its generation."""
        validated_session_id = _validate_identifier(session_id)
        validated_branch = _validate_branch(branch)
        validated_generation = _validate_positive_int(generation)
        with self._write_tx() as conn:
            bound = conn.execute(
                """
                SELECT 1
                FROM acp_linked_operation_receipts
                WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
                  AND (session_id IS NOT NULL OR state = 'recovery_required')
                LIMIT 1
                """,
                (validated_branch.user_id, validated_branch.run_id, validated_branch.branch_id, validated_generation),
            ).fetchone()
            if bound is not None:
                return False
            conn.execute(
                "UPDATE acp_linked_capacity_reservations SET session_id = NULL WHERE session_id = ?",
                (validated_session_id,),
            )
            cursor = conn.execute(
                """
                DELETE FROM sessions
                WHERE session_id = ? AND user_id = ? AND linked_run_id = ?
                  AND linked_branch_id = ? AND linked_generation = ?
                """,
                (
                    validated_session_id,
                    validated_branch.user_id,
                    validated_branch.run_id,
                    validated_branch.branch_id,
                    validated_generation,
                ),
            )
            return cursor.rowcount == 1

    @classmethod
    def _ensure_no_unsettled_prompt_receipts(
        cls,
        conn: sqlite3.Connection,
        sess: sqlite3.Row,
        *,
        exclude_receipt_id: str | None = None,
    ) -> None:
        if exclude_receipt_id is None:
            row = conn.execute(
                """
                SELECT 1
                FROM acp_linked_operation_receipts
                WHERE kind = 'prompt'
                  AND state IN ('pending', 'recovery_required')
                  AND (
                      session_id = ?
                      OR (user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?)
                  )
                LIMIT 1
                """,
                (
                    sess["session_id"],
                    sess["user_id"],
                    sess["linked_run_id"],
                    sess["linked_branch_id"],
                    sess["linked_generation"],
                ),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT 1
                FROM acp_linked_operation_receipts
                WHERE kind = 'prompt'
                  AND state IN ('pending', 'recovery_required')
                  AND receipt_id != ?
                  AND (
                      session_id = ?
                      OR (user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?)
                  )
                LIMIT 1
                """,
                (
                    exclude_receipt_id,
                    sess["session_id"],
                    sess["user_id"],
                    sess["linked_run_id"],
                    sess["linked_branch_id"],
                    sess["linked_generation"],
                ),
            ).fetchone()
        if row is not None:
            raise LinkedACPError("history_not_restorable")

    @classmethod
    def _load_and_validate_source_prefix(
        cls,
        conn: sqlite3.Connection,
        *,
        source_cut: SourceCut,
        user_id: int,
        now: datetime,
        retention_days: int,
        max_context_bytes: int | None,
    ) -> tuple[sqlite3.Row, list[sqlite3.Row], list[dict[str, str]], str, int]:
        source = conn.execute(
            "SELECT * FROM sessions WHERE session_id = ? AND user_id = ?",
            (source_cut.session_id, user_id),
        ).fetchone()
        if source is None:
            raise LinkedACPError("operation_not_found")
        if source["linked_history_status"] == "expired":
            raise LinkedACPError("history_expired")
        if source["linked_run_id"] is not None:
            if source["linked_history_status"] != "saved":
                raise LinkedACPError("history_not_restorable")
            cls._ensure_no_unsettled_prompt_receipts(conn, source)
        elif source["linked_history_status"] == "unavailable":
            raise LinkedACPError("history_not_restorable")
        inherited_anchor = cls._check_history_not_expired(source, now=now, retention_days=retention_days)
        rows = conn.execute(
            """
            SELECT message_index, role, content, timestamp, raw_data
            FROM session_messages
            WHERE session_id = ? AND message_index <= ?
            ORDER BY message_index ASC
            """,
            (source_cut.session_id, source_cut.message_index),
        ).fetchall()
        if not rows or int(rows[-1]["message_index"]) != source_cut.message_index:
            raise LinkedACPError("history_not_restorable")
        if [int(r["message_index"]) for r in rows] != list(range(source_cut.message_index + 1)):
            raise LinkedACPError("history_not_restorable")
        cleaned = validate_restorable_messages([dict(r) for r in rows])
        if compute_source_cut_fingerprint(cleaned) != source_cut.fingerprint:
            raise LinkedACPError("idempotency_input_conflict")
        payload_bytes = canonical_messages_bytes(cleaned)
        if max_context_bytes is not None and payload_bytes > max_context_bytes:
            raise LinkedACPError("retention_capacity_exceeded")
        return source, rows, cleaned, inherited_anchor, payload_bytes

    def measure_source_prefix(
        self,
        *,
        source_cut: SourceCut,
        user_id: int,
        now: datetime,
        retention_days: int = 30,
        max_context_bytes: int | None = None,
    ) -> int:
        """Validate a source prefix and return its canonical serialized payload byte length."""
        if not isinstance(source_cut, SourceCut):
            raise LinkedACPError("invalid_operation_claim")
        validated_user_id = _validate_non_negative_int(user_id)
        if not _is_exact_int(retention_days):
            raise ValueError("retention_days must be an exact integer")
        if max_context_bytes is not None and (not _is_exact_int(max_context_bytes) or max_context_bytes < 1):
            raise ValueError("max_context_bytes must be a positive exact integer")
        with self._write_tx() as conn:
            _, _, _, _, payload_bytes = self._load_and_validate_source_prefix(
                conn,
                source_cut=source_cut,
                user_id=validated_user_id,
                now=now,
                retention_days=retention_days,
                max_context_bytes=max_context_bytes,
            )
            return payload_bytes

    def copy_linked_prefix_session(
        self,
        *,
        source_cut: SourceCut,
        new_session_id: str,
        branch: BranchRef,
        generation: int,
        mode: str,
        now: datetime,
        retention_days: int = 30,
        max_context_bytes: int | None = None,
        policy_summary: dict[str, Any] | None = None,
        policy_snapshot_version: str | None = None,
        policy_snapshot_fingerprint: str | None = None,
    ) -> dict[str, Any]:
        """Atomically verify and copy a source prefix into a new linked ACP session."""
        if not isinstance(source_cut, SourceCut):
            raise LinkedACPError("invalid_operation_claim")
        validated_new_session_id = _validate_identifier(new_session_id)
        validated_branch = _validate_branch(branch)
        validated_generation = _validate_positive_int(generation)
        if mode not in {"background", "interactive"}:
            raise LinkedACPError("invalid_operation_claim")
        if not _is_exact_int(retention_days):
            raise ValueError("retention_days must be an exact integer")
        if max_context_bytes is not None and (not _is_exact_int(max_context_bytes) or max_context_bytes < 1):
            raise ValueError("max_context_bytes must be a positive exact integer")
        now_iso = _normalize_utc(now).isoformat()
        with self._write_tx() as conn:
            source, rows, cleaned, inherited_anchor, payload_bytes = self._load_and_validate_source_prefix(
                conn,
                source_cut=source_cut,
                user_id=validated_branch.user_id,
                now=now,
                retention_days=retention_days,
                max_context_bytes=max_context_bytes,
            )
            root_session_id = str(source["linked_root_session_id"] or source["session_id"])
            policy_json = json.dumps(policy_summary) if policy_summary is not None else None
            refreshed_at = now_iso if policy_summary is not None else None
            initial_history_status = "saved" if mode == "interactive" else "none"
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, user_id, agent_type, name, status, cwd,
                    created_at, last_activity_at, message_count,
                    tags, mcp_servers, persona_id, workspace_id, workspace_group_id,
                    scope_snapshot_id, policy_snapshot_version, policy_snapshot_fingerprint,
                    policy_snapshot_refreshed_at, policy_summary,
                    forked_from, needs_bootstrap, bootstrap_ready, auto_terminate_at_budget,
                    linked_run_id, linked_branch_id, linked_generation,
                    linked_root_session_id, linked_conversation_activity_at,
                    linked_history_status, linked_history_bytes
                ) VALUES (?, ?, ?, ?, 'active', '', ?, ?, ?, ?, '[]', ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 0, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    validated_new_session_id,
                    validated_branch.user_id,
                    source["agent_type"],
                    source["name"],
                    now_iso,
                    now_iso,
                    len(cleaned),
                    json.dumps([f"linked_mode:{mode}"]),
                    source["persona_id"],
                    source["workspace_id"],
                    source["workspace_group_id"],
                    source["scope_snapshot_id"],
                    policy_snapshot_version,
                    policy_snapshot_fingerprint,
                    refreshed_at,
                    policy_json,
                    source["session_id"],
                    validated_branch.run_id,
                    validated_branch.branch_id,
                    validated_generation,
                    root_session_id,
                    inherited_anchor,
                    initial_history_status,
                    payload_bytes,
                ),
            )
            for idx, (row, msg) in enumerate(zip(rows, cleaned, strict=True)):
                conn.execute(
                    """
                    INSERT INTO session_messages (session_id, message_index, role, content, timestamp, raw_data)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        validated_new_session_id,
                        idx,
                        msg["role"],
                        msg["content"],
                        row["timestamp"],
                        json.dumps(msg, sort_keys=True, ensure_ascii=False, separators=(",", ":")),
                    ),
                )
            conn.execute(
                """
                UPDATE acp_linked_capacity_reservations
                SET session_id = ?, updated_at = ?
                WHERE session_id IS NULL
                  AND EXISTS (
                      SELECT 1
                      FROM acp_linked_operation_receipts o
                      WHERE o.receipt_id = acp_linked_capacity_reservations.receipt_id
                        AND o.user_id = ? AND o.run_id = ? AND o.branch_id = ? AND o.generation = ?
                  )
                """,
                (
                    validated_new_session_id,
                    now_iso,
                    validated_branch.user_id,
                    validated_branch.run_id,
                    validated_branch.branch_id,
                    validated_generation,
                ),
            )
            inserted = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (validated_new_session_id,)).fetchone()
            if inserted is None:
                raise LinkedACPError("operation_not_found")
            data = self._db._row_to_dict(inserted)
            data["linked_mode"] = mode
            return data

    @classmethod
    def _read_history_in_tx(
        cls,
        conn: sqlite3.Connection,
        *,
        user_id: int,
        session_id: str,
        now: datetime,
        retention_seconds: int,
        require_linked: bool,
        allow_unprompted_bootstrap: bool,
        allow_saved_or_none_status: bool,
        exclude_receipt_id: str | None,
        not_found_code: str,
    ) -> list[dict[str, str]]:
        if require_linked:
            sess = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ? AND linked_run_id IS NOT NULL AND user_id = ?",
                (session_id, user_id),
            ).fetchone()
        else:
            sess = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ? AND user_id = ?",
                (session_id, user_id),
            ).fetchone()
        if sess is None:
            raise LinkedACPError(not_found_code)

        is_macro_linked = sess["linked_run_id"] is not None or ACPSessionsDB._has_macro_origin_in_conn(
            conn, session_id
        )
        if is_macro_linked:
            if sess["linked_history_status"] == "expired":
                raise LinkedACPError("history_expired")
            cls._check_history_not_expired_seconds(sess, now=now, retention_seconds=retention_seconds)
            if allow_saved_or_none_status:
                if sess["linked_history_status"] not in {"saved", "none"}:
                    raise LinkedACPError("history_not_restorable")
            else:
                can_bootstrap_none = (
                    allow_unprompted_bootstrap
                    and sess["linked_history_status"] == "none"
                    and bool(sess["needs_bootstrap"])
                )
                if sess["linked_history_status"] != "saved" and not can_bootstrap_none:
                    raise LinkedACPError("history_not_restorable")
            if sess["linked_run_id"] is not None:
                cls._ensure_no_unsettled_prompt_receipts(conn, sess, exclude_receipt_id=exclude_receipt_id)

        rows = conn.execute(
            """
            SELECT role, content, raw_data
            FROM session_messages
            WHERE session_id = ?
            ORDER BY message_index ASC
            """,
            (session_id,),
        ).fetchall()
        if not rows and allow_saved_or_none_status and sess["linked_history_status"] != "saved":
            return []
        return validate_restorable_messages([dict(r) for r in rows])

    def read_authorized_history(
        self,
        user_id: int,
        session_id: str,
        now: datetime,
        retention_seconds: int,
    ) -> list[dict[str, str]]:
        """Read sanitized history serialized against purge while enforcing owner, linkage, and expiry."""
        validated_user_id = _validate_non_negative_int(user_id)
        validated_session_id = _validate_identifier(session_id)
        if not _is_exact_int(retention_seconds):
            raise ValueError("retention_seconds must be an exact integer")
        with self._write_tx() as conn:
            return self._read_history_in_tx(
                conn,
                user_id=validated_user_id,
                session_id=validated_session_id,
                now=now,
                retention_seconds=retention_seconds,
                require_linked=False,
                allow_unprompted_bootstrap=True,
                allow_saved_or_none_status=True,
                exclude_receipt_id=None,
                not_found_code="session_not_found",
            )

    def read_linked_messages(
        self,
        user_id: int,
        session_id: str,
        *,
        now: datetime,
        retention_days: int = 30,
        allow_unprompted_bootstrap: bool = False,
        exclude_receipt_id: str | None = None,
    ) -> list[dict[str, str]]:
        """Read restorable text messages while serializing against purge and enforcing expiry."""
        validated_user_id = _validate_non_negative_int(user_id)
        validated_session_id = _validate_identifier(session_id)
        validated_exclude = _validate_identifier(exclude_receipt_id) if exclude_receipt_id is not None else None
        if not _is_exact_int(retention_days):
            raise ValueError("retention_days must be an exact integer")
        retention_seconds = retention_days * 86400 if retention_days >= 0 else -1
        with self._write_tx() as conn:
            return self._read_history_in_tx(
                conn,
                user_id=validated_user_id,
                session_id=validated_session_id,
                now=now,
                retention_seconds=retention_seconds,
                require_linked=True,
                allow_unprompted_bootstrap=allow_unprompted_bootstrap,
                allow_saved_or_none_status=False,
                exclude_receipt_id=validated_exclude,
                not_found_code="operation_not_found",
            )

    def record_linked_turn(
        self,
        *,
        receipt_id: str,
        session_id: str,
        turn_id: str,
        user_messages: list[dict[str, str]],
        assistant_text: str | None,
        now: datetime,
        history_status: str,
        clear_bootstrap: bool,
        complete_receipt: bool,
        usage: dict[str, int] | None = None,
    ) -> OperationReceipt:
        """Persist one linked turn idempotently by turn_id and update lifecycle accounting atomically."""
        validated_receipt_id = _validate_identifier(receipt_id)
        validated_session_id = _validate_identifier(session_id)
        validated_turn_id = _validate_identifier(turn_id)
        if history_status not in _VALID_HISTORY_STATUSES:
            raise LinkedACPError("invalid_operation_claim")
        if assistant_text is not None and type(assistant_text) is not str:
            raise LinkedACPError("capture_integrity_error")
        now_iso = _normalize_utc(now).isoformat()
        wall_iso = _utcnow_iso()

        with self._write_tx() as conn:
            rcpt = conn.execute(
                "SELECT * FROM acp_linked_operation_receipts WHERE receipt_id = ?",
                (validated_receipt_id,),
            ).fetchone()
            if rcpt is None:
                raise LinkedACPError("operation_not_found")
            if rcpt["kind"] != "prompt" or rcpt["turn_id"] != validated_turn_id:
                raise LinkedACPError("invalid_operation_claim")
            sess = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ? AND linked_run_id IS NOT NULL",
                (validated_session_id,),
            ).fetchone()
            if sess is None:
                raise LinkedACPError("operation_not_found")
            if (
                sess["user_id"],
                sess["linked_run_id"],
                sess["linked_branch_id"],
                sess["linked_generation"],
            ) != (rcpt["user_id"], rcpt["run_id"], rcpt["branch_id"], rcpt["generation"]):
                raise LinkedACPError("stale_branch_generation")

            existing_rows = conn.execute(
                "SELECT role, content, raw_data FROM session_messages WHERE session_id = ? ORDER BY message_index ASC",
                (validated_session_id,),
            ).fetchall()
            already_recorded = False
            for existing in existing_rows:
                raw_text = existing["raw_data"]
                if not isinstance(raw_text, str):
                    continue
                try:
                    parsed = json.loads(raw_text)
                except (TypeError, ValueError):
                    continue
                if isinstance(parsed, dict) and parsed.get("turn_id") == validated_turn_id:
                    already_recorded = True
                    break

            inserted = 0
            if not already_recorded:
                idx_row = conn.execute(
                    "SELECT COALESCE(MAX(message_index), -1) FROM session_messages WHERE session_id = ?",
                    (validated_session_id,),
                ).fetchone()
                next_idx = int(idx_row[0]) + 1 if idx_row is not None else 0
                for msg in user_messages:
                    raw_payload = json.dumps(
                        {"turn_id": validated_turn_id, "role": msg["role"], "content": msg["content"]},
                        sort_keys=True,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    conn.execute(
                        """
                        INSERT INTO session_messages (session_id, message_index, role, content, timestamp, raw_data)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (validated_session_id, next_idx, msg["role"], msg["content"], now_iso, raw_payload),
                    )
                    next_idx += 1
                    inserted += 1
                if assistant_text:
                    raw_payload = json.dumps(
                        {"turn_id": validated_turn_id, "role": "assistant", "content": assistant_text},
                        sort_keys=True,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    conn.execute(
                        """
                        INSERT INTO session_messages (session_id, message_index, role, content, timestamp, raw_data)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (validated_session_id, next_idx, "assistant", assistant_text, now_iso, raw_payload),
                    )
                    inserted += 1

            all_rows = conn.execute(
                "SELECT role, content FROM session_messages WHERE session_id = ? ORDER BY message_index ASC",
                (validated_session_id,),
            ).fetchall()
            measured_bytes = (
                canonical_messages_bytes([{"role": str(r["role"]), "content": str(r["content"])} for r in all_rows])
                if all_rows
                else 0
            )
            p_tokens = int(usage.get("prompt_tokens", 0)) if isinstance(usage, dict) and not already_recorded else 0
            c_tokens = (
                int(usage.get("completion_tokens", 0)) if isinstance(usage, dict) and not already_recorded else 0
            )
            t_tokens = int(usage.get("total_tokens", p_tokens + c_tokens)) if isinstance(usage, dict) and not already_recorded else 0

            next_bootstrap = 0 if (clear_bootstrap and history_status == "saved") else int(sess["needs_bootstrap"])
            next_activity = now_iso if history_status == "saved" else sess["linked_conversation_activity_at"]
            next_status = history_status if sess["linked_history_status"] != "unavailable" else "unavailable"
            conn.execute(
                """
                UPDATE sessions
                SET message_count = message_count + ?,
                    prompt_tokens = prompt_tokens + ?,
                    completion_tokens = completion_tokens + ?,
                    total_tokens = total_tokens + ?,
                    needs_bootstrap = ?,
                    linked_history_status = ?,
                    linked_history_bytes = ?,
                    linked_conversation_activity_at = ?,
                    last_activity_at = ?
                WHERE session_id = ? AND linked_run_id IS NOT NULL
                """,
                (
                    inserted,
                    p_tokens,
                    c_tokens,
                    t_tokens,
                    next_bootstrap,
                    next_status,
                    measured_bytes,
                    next_activity,
                    now_iso,
                    validated_session_id,
                ),
            )
            if history_status == "saved" and not already_recorded:
                conn.execute(
                    """
                    UPDATE acp_linked_branch_fences
                    SET history_revision = history_revision + 1,
                        updated_at = ?
                    WHERE user_id = ? AND run_id = ? AND branch_id = ?
                    """,
                    (now_iso, rcpt["user_id"], rcpt["run_id"], rcpt["branch_id"]),
                )
            if complete_receipt:
                if rcpt["state"] == "recovery_required":
                    raise LinkedACPError("recovery_required")
                conn.execute(
                    """
                    UPDATE acp_linked_operation_receipts
                    SET state = 'completed',
                        completed_at = COALESCE(completed_at, ?),
                        updated_at = ?
                    WHERE receipt_id = ?
                    """,
                    (wall_iso, wall_iso, validated_receipt_id),
                )
                conn.execute(
                    """
                    UPDATE acp_linked_capacity_reservations
                    SET storage_released = 1, updated_at = ?
                    WHERE receipt_id = ?
                    """,
                    (wall_iso, validated_receipt_id),
                )
            updated = conn.execute(
                "SELECT * FROM acp_linked_operation_receipts WHERE receipt_id = ?",
                (validated_receipt_id,),
            ).fetchone()
            if updated is None:
                raise LinkedACPError("operation_not_found")
            return self._row_to_receipt(updated, history_revision=self._history_revision_for_row(conn, updated))

    def check_linked_token_quota(self, session_id: str) -> dict[str, Any] | None:
        """Check budget_exhausted and per-session token quota for a linked ACP session."""
        validated_session_id = _validate_identifier(session_id)
        conn = self._db._get_conn()
        row = conn.execute(
            "SELECT budget_exhausted FROM sessions WHERE session_id = ? AND linked_run_id IS NOT NULL",
            (validated_session_id,),
        ).fetchone()
        if row is not None and bool(row["budget_exhausted"]):
            return {
                "code": "budget_exhausted",
                "message": "Session token budget has been exhausted",
            }
        return self._db.check_token_quota(validated_session_id)

    def check_linked_budget_and_mark_stop(self, session_id: str) -> bool:
        """Enforce token budget for a linked session and mark stop intent if exceeded."""
        validated_session_id = _validate_identifier(session_id)
        return self._db.check_budget_and_terminate(validated_session_id)

    def capture_source_cut(
        self,
        user_id: int,
        session_id: str,
        *,
        now: datetime,
        retention_days: int = 30,
        max_context_bytes: int | None = None,
    ) -> SourceCut:
        """Atomically verify ownership, expiry, and restorability and return a frozen SourceCut."""
        validated_user_id = _validate_non_negative_int(user_id)
        validated_session_id = _validate_identifier(session_id)
        if not _is_exact_int(retention_days):
            raise ValueError("retention_days must be an exact integer")
        if max_context_bytes is not None and (not _is_exact_int(max_context_bytes) or max_context_bytes < 1):
            raise ValueError("max_context_bytes must be a positive exact integer")
        with self._write_tx() as conn:
            source = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ? AND user_id = ?",
                (validated_session_id, validated_user_id),
            ).fetchone()
            if source is None:
                raise LinkedACPError("operation_not_found")
            if source["linked_history_status"] == "expired":
                raise LinkedACPError("history_expired")
            if source["linked_run_id"] is not None:
                if source["linked_history_status"] != "saved":
                    raise LinkedACPError("history_not_restorable")
                self._ensure_no_unsettled_prompt_receipts(conn, source)
            elif source["linked_history_status"] == "unavailable":
                raise LinkedACPError("history_not_restorable")
            self._check_history_not_expired(source, now=now, retention_days=retention_days)
            rows = conn.execute(
                """
                SELECT message_index, role, content, raw_data
                FROM session_messages
                WHERE session_id = ?
                ORDER BY message_index ASC
                """,
                (validated_session_id,),
            ).fetchall()
            if not rows or [int(r["message_index"]) for r in rows] != list(range(len(rows))):
                raise LinkedACPError("history_not_restorable")
            cleaned = validate_restorable_messages([dict(r) for r in rows])
            payload_bytes = canonical_messages_bytes(cleaned)
            if max_context_bytes is not None and payload_bytes > max_context_bytes:
                raise LinkedACPError("retention_capacity_exceeded")
            fingerprint = compute_source_cut_fingerprint(cleaned)
            return SourceCut(
                session_id=validated_session_id,
                message_index=int(rows[-1]["message_index"]),
                fingerprint=fingerprint,
            )

    def get_linked_turn_assistant_text(self, user_id: int, session_id: str, turn_id: str) -> str | None:
        """Read the durably captured assistant text for one owner-scoped linked turn_id."""
        validated_user_id = _validate_non_negative_int(user_id)
        validated_session_id = _validate_identifier(session_id)
        validated_turn_id = _validate_identifier(turn_id)
        conn = self._db._get_conn()
        sess = conn.execute(
            "SELECT 1 FROM sessions WHERE session_id = ? AND user_id = ? AND linked_run_id IS NOT NULL",
            (validated_session_id, validated_user_id),
        ).fetchone()
        if sess is None:
            return None
        rows = conn.execute(
            """
            SELECT content, raw_data
            FROM session_messages
            WHERE session_id = ? AND role = 'assistant'
            ORDER BY message_index DESC
            """,
            (validated_session_id,),
        ).fetchall()
        for row in rows:
            raw_text = row["raw_data"]
            if not isinstance(raw_text, str):
                continue
            try:
                parsed = json.loads(raw_text)
            except (TypeError, ValueError):
                continue
            if isinstance(parsed, dict) and parsed.get("turn_id") == validated_turn_id:
                return str(row["content"])
        return None

    def purge_temporary_branch_session(self, session_id: str, *, now: datetime | None = None) -> bool:
        """Delete one verified-stopped, reconciled temporary branch copy and release its storage."""
        validated_session_id = _validate_identifier(session_id)
        now_iso = _normalize_utc(now).isoformat() if now is not None else _utcnow_iso()
        with self._write_tx() as conn:
            sess = conn.execute(
                """
                SELECT session_id, user_id, status, linked_run_id, linked_branch_id, linked_generation,
                       linked_teardown_verified
                FROM sessions
                WHERE session_id = ? AND linked_run_id IS NOT NULL
                """,
                (validated_session_id,),
            ).fetchone()
            if sess is None:
                return False
            if sess["status"] != "closed" or not bool(sess["linked_teardown_verified"]):
                return False

            unreleased = conn.execute(
                """
                SELECT 1
                FROM acp_linked_capacity_reservations r
                LEFT JOIN acp_linked_operation_receipts o ON o.receipt_id = r.receipt_id
                WHERE r.runtime_slots > 0
                  AND r.runtime_released = 0
                  AND (
                      r.session_id = ?
                      OR (o.user_id = ? AND o.run_id = ? AND o.branch_id = ? AND o.generation = ?)
                  )
                LIMIT 1
                """,
                (
                    validated_session_id,
                    sess["user_id"],
                    sess["linked_run_id"],
                    sess["linked_branch_id"],
                    sess["linked_generation"],
                ),
            ).fetchone()
            if unreleased is not None:
                return False

            gen_receipts = conn.execute(
                """
                SELECT kind, state, runtime_state, runtime_stopped,
                       resources_destroyed, not_created, refs_reconciled
                FROM acp_linked_operation_receipts
                WHERE session_id = ?
                   OR (user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?)
                """,
                (
                    validated_session_id,
                    sess["user_id"],
                    sess["linked_run_id"],
                    sess["linked_branch_id"],
                    sess["linked_generation"],
                ),
            ).fetchall()
            if gen_receipts:
                if any(r["state"] == "pending" for r in gen_receipts):
                    return False
                if any(int(r["refs_reconciled"]) != 1 for r in gen_receipts):
                    return False
                lifecycle_receipts = [r for r in gen_receipts if r["kind"] in {"create", "reopen", "stop"}]
                if not lifecycle_receipts:
                    return False
                if any(
                    r["state"] != "completed" or r["runtime_state"] != "stopped" or not _is_receipt_stopped(r)
                    for r in lifecycle_receipts
                ):
                    return False

            conn.execute(
                """
                UPDATE acp_linked_capacity_reservations
                SET storage_released = 1, updated_at = ?
                WHERE session_id = ?
                   OR receipt_id IN (
                       SELECT receipt_id
                       FROM acp_linked_operation_receipts
                       WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
                   )
                """,
                (
                    now_iso,
                    validated_session_id,
                    sess["user_id"],
                    sess["linked_run_id"],
                    sess["linked_branch_id"],
                    sess["linked_generation"],
                ),
            )
            conn.execute("DELETE FROM session_messages WHERE session_id = ?", (validated_session_id,))
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (validated_session_id,))
            return True
