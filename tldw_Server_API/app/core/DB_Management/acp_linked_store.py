"""Transactional SQLite DAO for linked ACP branch fences and operation receipts."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
    BranchRef,
    LinkedACPError,
    OperationReceipt,
    StopEvidence,
    replay_or_conflict,
)
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB

_VALID_OPERATION_KINDS = frozenset({"create", "prompt", "reopen", "stop"})
_MAX_IDENTIFIER_LENGTH = 256


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_exact_int(value: object) -> bool:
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
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            completed_at=row["completed_at"],
        )

    @staticmethod
    def _fetch_fence(conn: sqlite3.Connection, branch: BranchRef) -> sqlite3.Row | None:
        return conn.execute(
            """
            SELECT user_id, run_id, branch_id, current_generation, history_revision,
                   latest_session_id, root_session_id, active_receipt_id, updated_at
            FROM acp_linked_branch_fences
            WHERE user_id = ? AND run_id = ? AND branch_id = ?
            """,
            (branch.user_id, branch.run_id, branch.branch_id),
        ).fetchone()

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
                return replay_or_conflict(
                    receipt,
                    input_fingerprint=validated_fp,
                    expected_generation=exp_gen,
                    expected_history_revision=exp_rev,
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
            current_rev = int(fence["history_revision"])
            if current_gen != exp_gen or current_rev != exp_rev:
                raise LinkedACPError("stale_branch_generation")

            receipt_id = uuid.uuid4().hex
            session_id: str | None = None
            turn_id: str | None = None
            runtime_state = "not_created"
            generation = current_gen

            if kind in {"create", "reopen"}:
                self._check_can_claim_create(conn, validated, current_gen)
                generation = current_gen + 1
                runtime_state = "creating"
            elif kind == "prompt":
                if current_gen < 1:
                    raise LinkedACPError("invalid_operation_claim")
                self._check_can_claim_prompt(conn, validated, current_gen)
                turn_id = uuid.uuid4().hex
                session_id = fence["latest_session_id"]
                runtime_state = "active" if session_id is not None else "not_created"
            else:  # kind == "stop"
                if current_gen < 1:
                    raise LinkedACPError("invalid_operation_claim")
                bound_create = conn.execute(
                    """
                    SELECT session_id
                    FROM acp_linked_operation_receipts
                    WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
                      AND kind IN ('create', 'reopen') AND session_id IS NOT NULL
                    LIMIT 1
                    """,
                    (validated.user_id, validated.run_id, validated.branch_id, current_gen),
                ).fetchone()
                session_id = bound_create["session_id"] if bound_create is not None else None
                runtime_state = "stopping"

            conn.execute(
                """
                UPDATE acp_linked_branch_fences
                SET current_generation = ?, active_receipt_id = ?, updated_at = ?
                WHERE user_id = ? AND run_id = ? AND branch_id = ?
                """,
                (generation, receipt_id, now, validated.user_id, validated.run_id, validated.branch_id),
            )
            conn.execute(
                """
                INSERT INTO acp_linked_operation_receipts (
                    receipt_id, user_id, run_id, branch_id, generation,
                    expected_generation, expected_history_revision,
                    kind, idempotency_key, input_fingerprint,
                    state, runtime_state, session_id, turn_id,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?)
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
                    runtime_state,
                    session_id,
                    turn_id,
                    now,
                    now,
                ),
            )
            inserted = conn.execute(
                "SELECT * FROM acp_linked_operation_receipts WHERE receipt_id = ?",
                (receipt_id,),
            ).fetchone()
            assert inserted is not None  # nosec B101
            return self._row_to_receipt(inserted, history_revision=current_rev)

    @staticmethod
    def _check_can_claim_create(conn: sqlite3.Connection, branch: BranchRef, current_gen: int) -> None:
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
        if any(_is_receipt_stopped(row) for row in rows):
            return
        raise LinkedACPError("cleanup_pending")

    @staticmethod
    def _check_can_claim_prompt(conn: sqlite3.Connection, branch: BranchRef, current_gen: int) -> None:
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
            if (
                row["state"] == "recovery_required"
                or bool(row["runtime_stopped"])
                or bool(row["resources_destroyed"])
                or bool(row["not_created"])
                or row["runtime_state"] in {"stopped", "unknown"}
                or (row["kind"] != "stop" and row["runtime_state"] == "stopping")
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
            if row["kind"] != "stop" and any(gen_row["kind"] == "stop" for gen_row in gen_rows):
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
                conn.execute(
                    """
                    UPDATE acp_linked_operation_receipts
                    SET session_id = ?, owner_id = ?, epoch = ?, runtime_state = 'active', updated_at = ?
                    WHERE receipt_id = ?
                    """,
                    (validated_session_id, validated_owner_id, validated_epoch, now, validated_receipt_id),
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

    @staticmethod
    def _validate_stop_evidence_for_row(row: sqlite3.Row, evidence: StopEvidence) -> None:
        if evidence.not_created and (
            row["session_id"] is not None or bool(row["runtime_stopped"]) or bool(row["resources_destroyed"])
        ):
            raise LinkedACPError("stop_evidence_mismatch")
        if bool(row["not_created"]) and not evidence.not_created:
            raise LinkedACPError("stop_evidence_mismatch")
        if bool(row["runtime_stopped"]) and not evidence.runtime_stopped:
            raise LinkedACPError("stop_evidence_mismatch")
        if bool(row["resources_destroyed"]) and not evidence.resources_destroyed:
            raise LinkedACPError("stop_evidence_mismatch")

    def mark_stop(self, receipt_id: str, evidence: StopEvidence) -> bool:
        """Persist stop evidence and return True only when stop completion is proven."""
        validated_receipt_id = _validate_identifier(receipt_id)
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

            sibling_rows = conn.execute(
                """
                SELECT *
                FROM acp_linked_operation_receipts
                WHERE user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?
                  AND receipt_id != ?
                  AND kind IN ('create', 'reopen', 'stop')
                """,
                (row["user_id"], row["run_id"], row["branch_id"], row["generation"], validated_receipt_id),
            ).fetchall()

            if row["kind"] == "stop":
                cascade_targets = [sib for sib in sibling_rows if sib["kind"] in {"create", "reopen"}]
            else:
                cascade_targets = [sib for sib in sibling_rows if sib["kind"] == "stop"]
            for sib in cascade_targets:
                if (
                    row["kind"] == "stop"
                    or evidence.not_created
                    or (evidence.runtime_stopped and evidence.resources_destroyed)
                ):
                    self._validate_stop_evidence_for_row(sib, evidence)

            is_stopped = evidence.not_created or (evidence.runtime_stopped and evidence.resources_destroyed)
            if is_stopped:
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
                    if row["kind"] == "stop" or sib["state"] == "pending":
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
            assert updated is not None  # nosec B101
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
            updated = conn.execute(
                "SELECT * FROM acp_linked_operation_receipts WHERE receipt_id = ?",
                (validated_receipt_id,),
            ).fetchone()
            assert updated is not None  # nosec B101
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
    ) -> dict[str, Any]:
        """Register an ACP session row and attach linked metadata via DAO methods."""
        self._db.register_session(
            session_id=session_id,
            user_id=user_id,
            agent_type=agent_type,
            name=name,
        )
        activity_anchor = conversation_activity_at if conversation_activity_at is not None else _utcnow_iso()
        with self._write_tx() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET linked_run_id = ?,
                    linked_branch_id = ?,
                    linked_generation = ?,
                    linked_root_session_id = ?,
                    linked_conversation_activity_at = ?,
                    linked_history_status = ?,
                    linked_history_bytes = ?
                WHERE session_id = ?
                """,
                (
                    run_id,
                    branch_id,
                    generation,
                    root_session_id or session_id,
                    activity_anchor,
                    history_status,
                    int(history_bytes),
                    session_id,
                ),
            )
        seeded = self._db.get_session(session_id)
        assert seeded is not None  # nosec B101
        return seeded
