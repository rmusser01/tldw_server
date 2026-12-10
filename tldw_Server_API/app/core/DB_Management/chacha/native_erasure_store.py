"""Owner-locked original request bindings and immutable phase delivery authority."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import DsrExecutionReceipt
from tldw_Server_API.app.core.testing import env_flag_enabled

from .native_erasure_types import PHASES, ChatCleanupWork, ChatErasureEpoch, _counter, _identity
from .native_fork_store import NativeForkStoreError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


class NativeErasureStore:
    """Durable erasure authority; Jobs and physical inventory are separate consumers."""

    def __init__(self, db: CharactersRAGDB) -> None:
        self._db = db

    def _lock(self, *, conn: Any):
        return self._db.native_owners.lock(self._db.client_id, conn=conn, create=False)

    @staticmethod
    def _epoch(row) -> ChatErasureEpoch:
        return ChatErasureEpoch(**{name: row[name] for name in ChatErasureEpoch.__dataclass_fields__})

    def get_epoch_or_none(self, closed_epoch: int, *, conn: Any) -> ChatErasureEpoch | None:
        """Internal read for low-level reopen fencing, without provisioning authority."""
        _counter(closed_epoch, 1)
        row = conn.execute(
            "SELECT * FROM native_chat_erasure_epochs WHERE client_id = ? AND closed_epoch = ?",
            (self._db.client_id, closed_epoch),
        ).fetchone()
        return self._epoch(row) if row is not None else None

    def get_epoch(self, closed_epoch: int, *, conn: Any) -> ChatErasureEpoch:
        """Resolve retained original proof even while current admission is closed."""
        owner = self._lock(conn=conn)
        epoch = self.get_epoch_or_none(closed_epoch, conn=conn)
        if epoch is None:
            raise NativeForkStoreError("native_erasure_epoch_missing")
        if epoch.owner_namespace_id != owner["owner_namespace_id"]:
            raise NativeForkStoreError("native_owner_namespace_stale")
        return epoch

    def get_request_epoch(self, execution_id: str, *, conn: Any) -> ChatErasureEpoch | None:
        """Read the binding's original epoch; current owner epoch never substitutes."""
        _identity(execution_id, opaque=True)
        owner = self._lock(conn=conn)
        row = conn.execute(
            "SELECT * FROM native_chat_erasure_requests WHERE client_id = ? AND execution_id = ?",
            (self._db.client_id, execution_id),
        ).fetchone()
        if row is None:
            return None
        if row["owner_namespace_id"] != owner["owner_namespace_id"]:
            raise NativeForkStoreError("native_owner_namespace_stale")
        return self.get_epoch(row["closed_epoch"], conn=conn)

    def _insert_work(self, epoch: ChatErasureEpoch, *, conn: Any) -> None:
        now = self._db._get_current_utc_timestamp_iso()
        conn.execute(
            "INSERT INTO native_chat_cleanup_work (work_id, client_id, owner_namespace_id, kind, phase, delivery_generation, candidate_id, attempt_generation, closed_epoch, state, attempts, created_at, updated_at) VALUES (?, ?, ?, 'epoch_phase', ?, 1, NULL, NULL, ?, 'pending', 0, ?, ?)",
            (uuid4().hex, epoch.client_id, epoch.owner_namespace_id, epoch.phase, epoch.closed_epoch, now, now),
        )

    @staticmethod
    def _work(row: Any) -> ChatCleanupWork:
        return ChatCleanupWork(**{name: row[name] for name in ChatCleanupWork.__dataclass_fields__})

    def ensure_candidate_work(self, candidate_id: str, attempt_generation: int, *, conn: Any) -> ChatCleanupWork:
        """Record one cleanup item for an unclaimed candidate generation."""
        _identity(candidate_id)
        _counter(attempt_generation, 1)
        namespace = self._lock(conn=conn)["owner_namespace_id"]
        client_id = self._db.client_id
        lookup = (
            "SELECT * FROM native_chat_cleanup_work WHERE client_id = ? AND owner_namespace_id = ? "
            "AND kind = 'candidate_generation' AND phase = 'settle_assets' AND candidate_id = ? "
            "AND attempt_generation = ?"
        )
        identity = (client_id, namespace, candidate_id, attempt_generation)
        existing = conn.execute(lookup, identity).fetchone()
        if existing is not None:
            return self._work(existing)
        candidate = conn.execute(
            "SELECT op.admission_namespace_id FROM native_chat_asset_candidates AS candidate "
            "JOIN native_chat_operations AS op ON op.client_id = candidate.client_id "
            "AND op.operation_kind = candidate.operation_kind AND op.operation_id = candidate.operation_id "
            "AND op.owner_key = candidate.owner_key WHERE candidate.client_id = ? "
            "AND candidate.candidate_id = ? AND candidate.attempt_generation = ? "
            "AND candidate.state = 'adopted' AND op.state IN ('committed', 'gone')",
            (client_id, candidate_id, attempt_generation),
        ).fetchone()
        if candidate is None or candidate["admission_namespace_id"] not in (None, namespace):
            raise NativeForkStoreError("native_cleanup_candidate_stale")
        if conn.execute(
            "SELECT 1 FROM native_chat_asset_claims WHERE client_id = ? AND candidate_id = ? AND state = 'live' LIMIT 1",
            (client_id, candidate_id),
        ).fetchone() is not None:
            raise NativeForkStoreError("candidate_still_claimed")
        now = self._db._get_current_utc_timestamp_iso()
        work_id = uuid4().hex
        # Retain historical cleanup debt without issuing work that can touch bytes.
        blocker = "native_ownership_repair_required" if candidate["admission_namespace_id"] is None else None
        conn.execute(
            "INSERT INTO native_chat_cleanup_work "
            "(work_id, client_id, owner_namespace_id, kind, phase, delivery_generation, candidate_id, "
            "attempt_generation, closed_epoch, state, attempts, blocker_code, created_at, updated_at) "
            "VALUES (?, ?, ?, 'candidate_generation', 'settle_assets', 1, ?, ?, NULL, ?, 0, ?, ?, ?)",
            (work_id, *identity, "blocked" if blocker else "pending", blocker, now, now),
        )
        row = conn.execute(lookup, identity).fetchone()
        if row is None:
            raise NativeForkStoreError("native_cleanup_work_missing")
        return self._work(row)

    def get_work(self, work_id: str, *, conn: Any) -> ChatCleanupWork:
        """Resolve work in the current handle's original owner namespace."""
        _identity(work_id)
        namespace = self._lock(conn=conn)["owner_namespace_id"]
        row = conn.execute(
            "SELECT * FROM native_chat_cleanup_work WHERE client_id = ? AND owner_namespace_id = ? AND work_id = ?",
            (self._db.client_id, namespace, work_id),
        ).fetchone()
        if row is None:
            raise NativeForkStoreError("native_cleanup_work_missing")
        return self._work(row)

    def list_due_work(
        self, *, after_work_id: str, limit: int, now: datetime, conn: Any,
    ) -> tuple[ChatCleanupWork, ...]:
        """Find pending work without relying on the original conversation."""
        if after_work_id != "":
            _identity(after_work_id)
        _counter(limit, 1)
        if limit > 1000 or not isinstance(now, datetime) or now.utcoffset() is None:
            raise ValueError("invalid_native_cleanup_page")
        namespace = self._lock(conn=conn)["owner_namespace_id"]
        rows = conn.execute(
            "SELECT * FROM native_chat_cleanup_work WHERE client_id = ? AND owner_namespace_id = ? "
            "AND state = 'pending' AND work_id > ? AND (next_attempt_at IS NULL OR next_attempt_at <= ?) "
            "ORDER BY work_id LIMIT ?",
            (self._db.client_id, namespace, after_work_id, now.astimezone(timezone.utc).isoformat(), limit),
        ).fetchall()
        return tuple(self._work(row) for row in rows)

    def bind_request(self, receipt: DsrExecutionReceipt, *, conn: Any) -> ChatErasureEpoch:
        """Join or close under only the owner row lock, atomically persisting work."""
        if (
            not isinstance(receipt, DsrExecutionReceipt)
            or "chat_messages" not in receipt.categories
            or receipt.subject.client_id != self._db.client_id
            or str(receipt.subject.user_id) != self._db.owner_user_id
        ):
            raise NativeForkStoreError("native_erasure_request_mismatch")
        owner = self._lock(conn=conn)
        if receipt.subject.owner_namespace_id != owner["owner_namespace_id"]:
            raise NativeForkStoreError("native_owner_namespace_stale")
        binding = conn.execute(
            "SELECT * FROM native_chat_erasure_requests WHERE client_id = ? AND execution_id = ?",
            (self._db.client_id, receipt.execution_id),
        ).fetchone()
        if binding is not None:
            if (
                binding["request_id"] != receipt.request_id
                or binding["owner_namespace_id"] != receipt.subject.owner_namespace_id
            ):
                raise NativeForkStoreError("native_erasure_request_mismatch")
            return self.get_epoch(binding["closed_epoch"], conn=conn)
        if not env_flag_enabled("CHAT_ERASURE_ENABLED"):
            raise NativeForkStoreError("native_erasure_disabled")
        if owner["writer_protocol_version"] != 1:
            raise NativeForkStoreError("native_erasure_writer_protocol_unqualified")
        if owner["state"] == "erasing":
            epoch = self.get_epoch_or_none(owner["admission_epoch"], conn=conn)
            if epoch is None:
                raise NativeForkStoreError("native_erasure_legacy_closure")
            if epoch.phase in ("verified", "reopened"):
                raise NativeForkStoreError("native_erasure_epoch_complete")
        else:
            closed = self._db.native_owners.close_admission(
                self._db.client_id, expected_epoch=owner["admission_epoch"], conn=conn
            )
            now = self._db._get_current_utc_timestamp_iso()
            conn.execute(
                "INSERT INTO native_chat_erasure_epochs (client_id, owner_namespace_id, closed_epoch, phase, revision, completion_id, deleted_messages, created_at, updated_at) VALUES (?, ?, ?, 'purge', 0, NULL, 0, ?, ?)",
                (self._db.client_id, owner["owner_namespace_id"], closed, now, now),
            )
            epoch = self.get_epoch(closed, conn=conn)
            self._insert_work(epoch, conn=conn)
        now = self._db._get_current_utc_timestamp_iso()
        conn.execute(
            "INSERT INTO native_chat_erasure_requests (client_id, execution_id, request_id, owner_namespace_id, closed_epoch, acknowledgment_state, created_at, updated_at) VALUES (?, ?, ?, ?, ?, 'pending', ?, ?)",
            (
                self._db.client_id,
                receipt.execution_id,
                receipt.request_id,
                owner["owner_namespace_id"],
                epoch.closed_epoch,
                now,
                now,
            ),
        )
        return epoch

    def _advance(
        self, epoch: ChatErasureEpoch, *, next_phase: str, completion_id: str | None, conn: Any
    ) -> ChatErasureEpoch:
        now = self._db._get_current_utc_timestamp_iso()
        updated = conn.execute(
            "UPDATE native_chat_erasure_epochs SET phase = ?, revision = revision + 1, completion_id = ?, updated_at = ? WHERE client_id = ? AND owner_namespace_id = ? AND closed_epoch = ? AND phase = ? AND revision = ?",
            (
                next_phase,
                completion_id,
                now,
                epoch.client_id,
                epoch.owner_namespace_id,
                epoch.closed_epoch,
                epoch.phase,
                epoch.revision,
            ),
        )
        if updated.rowcount != 1:
            raise NativeForkStoreError("native_erasure_phase_stale")
        work = conn.execute(
            "UPDATE native_chat_cleanup_work SET state = 'verified', blocker_code = NULL, next_attempt_at = NULL, updated_at = ? WHERE client_id = ? AND owner_namespace_id = ? AND closed_epoch = ? AND phase = ? AND kind = 'epoch_phase' AND state = 'pending'",
            (now, epoch.client_id, epoch.owner_namespace_id, epoch.closed_epoch, epoch.phase),
        )
        if work.rowcount != 1:
            raise NativeForkStoreError("native_erasure_work_incomplete")
        result = self.get_epoch(epoch.closed_epoch, conn=conn)
        self._insert_work(result, conn=conn)
        return result

    def advance_phase(
        self, closed_epoch: int, *, expected_revision: int, expected_phase: str, next_phase: str, conn: Any
    ) -> ChatErasureEpoch:
        """Advance one allowed phase and its immutable work identity atomically."""
        _counter(expected_revision)
        epoch = self.get_epoch(closed_epoch, conn=conn)
        if epoch.revision != expected_revision or epoch.phase != expected_phase:
            raise NativeForkStoreError("native_erasure_phase_stale")
        if expected_phase not in PHASES[:4] or next_phase != PHASES[PHASES.index(expected_phase) + 1]:
            raise NativeForkStoreError("native_erasure_phase_invalid")
        return self._advance(epoch, next_phase=next_phase, completion_id=None, conn=conn)

    def mark_verified(self, closed_epoch: int, *, expected_revision: int, conn: Any) -> ChatErasureEpoch:
        """Publish same-epoch completion after the trusted verifier finishes."""
        _counter(expected_revision)
        epoch = self.get_epoch(closed_epoch, conn=conn)
        if epoch.revision != expected_revision or epoch.phase != "verify":
            raise NativeForkStoreError("native_erasure_phase_stale")
        return self._advance(epoch, next_phase="verified", completion_id=uuid4().hex, conn=conn)

    def reopen_verified(self, closed_epoch: int, *, completion_id: str, conn: Any) -> ChatErasureEpoch:
        """Compose original persisted completion with owner reopen CAS, preserving proof."""
        _identity(completion_id, opaque=True)
        epoch = self.get_epoch(closed_epoch, conn=conn)
        owner = self._lock(conn=conn)
        if epoch.phase not in ("verified", "reopened") or epoch.completion_id != completion_id:
            raise NativeForkStoreError("native_erasure_completion_stale")
        if owner["admission_epoch"] != closed_epoch:
            raise NativeForkStoreError("native_owner_epoch_stale")
        self._db.native_owners.reopen_admission(
            epoch.client_id, closed_epoch=closed_epoch, completion_id=completion_id, conn=conn
        )
        if epoch.phase == "reopened":
            return epoch
        reopened = self._advance(epoch, next_phase="reopened", completion_id=completion_id, conn=conn)
        self._finish_acknowledgments(reopened, conn=conn)
        return reopened

    def _finish_acknowledgments(self, epoch: ChatErasureEpoch, *, conn: Any) -> None:
        """Retire reopened discovery once every original request is acknowledged."""
        if epoch.phase != "reopened":
            return
        pending = conn.execute(
            "SELECT 1 FROM native_chat_erasure_requests WHERE client_id = ? AND owner_namespace_id = ? AND closed_epoch = ? AND acknowledgment_state = 'pending' LIMIT 1",
            (epoch.client_id, epoch.owner_namespace_id, epoch.closed_epoch),
        ).fetchone()
        if pending is None:
            conn.execute(
                "UPDATE native_chat_cleanup_work SET state = 'verified', updated_at = ? WHERE client_id = ? AND owner_namespace_id = ? AND closed_epoch = ? AND kind = 'epoch_phase' AND phase = 'reopened' AND state = 'pending'",
                (
                    self._db._get_current_utc_timestamp_iso(),
                    epoch.client_id,
                    epoch.owner_namespace_id,
                    epoch.closed_epoch,
                ),
            )

    def acknowledge_request(self, execution_id: str, *, completion_id: str, conn: Any) -> None:
        """Retain acknowledgment on the original binding without reopening newer work."""
        _identity(completion_id, opaque=True)
        epoch = self.get_request_epoch(execution_id, conn=conn)
        if epoch is None or epoch.phase not in ("verified", "reopened") or epoch.completion_id != completion_id:
            raise NativeForkStoreError("native_erasure_completion_stale")
        now = self._db._get_current_utc_timestamp_iso()
        conn.execute(
            "UPDATE native_chat_erasure_requests SET acknowledgment_state = 'acknowledged', updated_at = ? WHERE client_id = ? AND execution_id = ? AND owner_namespace_id = ? AND closed_epoch = ?",
            (now, self._db.client_id, execution_id, epoch.owner_namespace_id, epoch.closed_epoch),
        )
        self._finish_acknowledgments(epoch, conn=conn)
