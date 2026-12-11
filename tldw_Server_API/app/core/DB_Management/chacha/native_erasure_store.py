"""Owner-locked original request bindings and immutable phase delivery authority."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import DsrExecutionReceipt, FrozenChatSubject
from tldw_Server_API.app.core.config_sections.chat import chat_erasure_enabled
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

from .native_erasure_types import (
    PHASES,
    ChatCleanupWork,
    ChatErasureCandidate,
    ChatErasureEpoch,
    ErasedAssetIdentity,
    ErasedAssetReceipt,
    NativeAssetSettlementSource,
    _counter,
    _identity,
)
from .native_fork_store import NativeForkStoreError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Chat.native_fork_projection import AuthorizedNativeOwner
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

    def get_request_epoch(
        self, execution_id: str, *, conn: Any, request_id: int | None = None,
    ) -> ChatErasureEpoch | None:
        """Read the binding's original epoch; current owner epoch never substitutes."""
        _identity(execution_id, opaque=True)
        if request_id is not None:
            _counter(request_id, 1)
        owner = self._lock(conn=conn)
        row = conn.execute(
            "SELECT * FROM native_chat_erasure_requests WHERE client_id = ? AND execution_id = ?",
            (self._db.client_id, execution_id),
        ).fetchone()
        if row is None:
            return None
        if row["owner_namespace_id"] != owner["owner_namespace_id"]:
            raise NativeForkStoreError("native_owner_namespace_stale")
        if request_id is not None and row["request_id"] != request_id:
            raise NativeForkStoreError("native_erasure_request_mismatch")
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
        if not chat_erasure_enabled():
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


    @staticmethod
    def _validate_limit(limit: int) -> None:
        _counter(limit, 1)
        if limit > 1000:
            raise ValueError("native_erasure_page_limit")

    @staticmethod
    def _require_operation_provenance(epoch: ChatErasureEpoch, *, conn: Any) -> None:
        if conn.execute(
            "SELECT 1 FROM native_chat_operations WHERE client_id=? AND "
            "(admission_namespace_id IS NULL OR admission_epoch IS NULL OR admission_namespace_id<>? "
            "OR admission_epoch<0 OR admission_epoch>=?) LIMIT 1",
            (epoch.client_id, epoch.owner_namespace_id, epoch.closed_epoch),
        ).fetchone() is not None:
            raise NativeForkStoreError("native_ownership_repair_required")

    def _retire_preparing_operations(self, closed_epoch: int, *, limit: int, conn: Any) -> ChatErasureEpoch:
        """Take operation locks first and retire leases that can no longer publish."""
        epoch = self.get_epoch_or_none(closed_epoch, conn=conn)
        if epoch is None:
            raise NativeForkStoreError("native_erasure_epoch_missing")
        lock = " FOR UPDATE" if self._db.backend_type == BackendType.POSTGRESQL else ""
        rows = conn.execute(
            "SELECT operation_kind,operation_id,attempt_generation,lease_expires_at FROM native_chat_operations "
            "WHERE client_id=? AND admission_namespace_id=? AND admission_epoch<? AND state='preparing' "
            "ORDER BY operation_kind,operation_id LIMIT ?" + lock,  # nosec B608 - fixed backend-only lock.
            (epoch.client_id, epoch.owner_namespace_id, closed_epoch, limit),
        ).fetchall()
        epoch = self._settlement_epoch(closed_epoch, phase="purge", conn=conn)
        self._require_operation_provenance(epoch, conn=conn)
        now = datetime.now(timezone.utc)
        for row in rows:
            lease, generation = row["lease_expires_at"], row["attempt_generation"]
            try:
                if generation == 0 and lease is None:
                    continue
                end = datetime.fromisoformat(lease)
                if end.utcoffset() is None or generation < 1:
                    raise ValueError
            except (TypeError, ValueError):
                raise NativeForkStoreError("operation_lease_invalid") from None
            if end > now:
                raise NativeForkStoreError("native_erasure_incomplete")
        for row in rows:
            changed = conn.execute(
                "UPDATE native_chat_operations SET state='expired',terminal_reason='owner_erasure',updated_at=? "
                "WHERE client_id=? AND admission_namespace_id=? AND admission_epoch<? "
                "AND operation_kind=? AND operation_id=? AND state='preparing'",
                (now.isoformat(), epoch.client_id, epoch.owner_namespace_id, closed_epoch,
                 row["operation_kind"], row["operation_id"]),
            ).rowcount
            if changed != 1:
                raise NativeForkStoreError("native_erasure_phase_stale")
        return epoch

    def _has_preparing_operations(self, *, conn: Any) -> bool:
        return conn.execute(
            "SELECT 1 FROM native_chat_operations WHERE client_id=? AND state='preparing' LIMIT 1",
            (self._db.client_id,),
        ).fetchone() is not None

    @staticmethod
    def _undelivered_candidates(epoch: ChatErasureEpoch, *, limit: int, conn: Any) -> list[Any]:
        return conn.execute(
            """SELECT c.candidate_id,c.attempt_generation FROM native_chat_asset_candidates c
               WHERE c.client_id=? AND NOT EXISTS (SELECT 1 FROM native_chat_cleanup_work w
                   WHERE w.client_id=c.client_id AND w.owner_namespace_id=? AND w.kind='candidate_generation'
                   AND w.candidate_id=c.candidate_id AND w.attempt_generation=c.attempt_generation)
               ORDER BY c.candidate_id LIMIT ?""",
            (epoch.client_id, epoch.owner_namespace_id, limit),
        ).fetchall()

    def purge_owned_chats(self, closed_epoch: int, *, limit: int) -> int:
        """Retire old leases, then purge one bounded page of both owned chat scopes."""
        self._validate_limit(limit)
        self._db.workspace_chat_startups.require_outermost()
        with self._db.transaction() as conn:
            epoch = self._retire_preparing_operations(closed_epoch, limit=limit, conn=conn)
            if self._has_preparing_operations(conn=conn):
                return 0
            chats = conn.execute(
                "SELECT id FROM conversations WHERE client_id=? ORDER BY id LIMIT ?",
                (epoch.client_id, limit),
            ).fetchall()
        # Each graph purge takes operation locks before rechecking the closed epoch.
        deleted = sum(
            self._db.conversation_store.hard_delete_conversation(chat["id"], erasure_epoch=closed_epoch)
            for chat in chats
        )
        if chats:
            return deleted
        with self._db.transaction() as conn:
            epoch = self._settlement_epoch(closed_epoch, phase="purge", conn=conn)
            self._require_no_live_claims(conn=conn)
            stamp = self._db._get_current_utc_timestamp_iso()
            for candidate in self._undelivered_candidates(epoch, limit=limit, conn=conn):
                conn.execute(
                    "INSERT INTO native_chat_cleanup_work (work_id,client_id,owner_namespace_id,kind,phase,"
                    "delivery_generation,candidate_id,attempt_generation,state,attempts,created_at,updated_at) "
                    "VALUES (?,?,?,'candidate_generation','settle_assets',1,?,?,'pending',0,?,?)",
                    (uuid4().hex, epoch.client_id, epoch.owner_namespace_id, candidate["candidate_id"],
                     candidate["attempt_generation"], stamp, stamp),
                )
        return 0

    def require_purge_drained(self, closed_epoch: int, *, conn: Any) -> None:
        """Require the exact closure to have no graph, live claims or undiscovered work."""
        epoch = self._settlement_epoch(closed_epoch, phase="purge", conn=conn)
        self._require_operation_provenance(epoch, conn=conn)
        self._require_no_live_claims(conn=conn)
        if (
            self._has_preparing_operations(conn=conn)
            or conn.execute("SELECT 1 FROM conversations WHERE client_id=? LIMIT 1", (epoch.client_id,)).fetchone()
            or self._undelivered_candidates(epoch, limit=1, conn=conn)
        ):
            raise NativeForkStoreError("native_erasure_incomplete")

    def _require_no_live_claims(self, *, conn: Any) -> None:
        if conn.execute(
            "SELECT 1 FROM native_chat_asset_claims WHERE client_id=? AND state='live' LIMIT 1",
            (self._db.client_id,),
        ).fetchone() is not None:
            raise NativeForkStoreError("native_erasure_incomplete")

    def _count_purged_messages(self, epoch: ChatErasureEpoch, count: int, *, conn: Any) -> None:
        changed = conn.execute(
            "UPDATE native_chat_erasure_epochs SET deleted_messages=deleted_messages+?,updated_at=? "
            "WHERE client_id=? AND owner_namespace_id=? AND closed_epoch=? AND phase='purge' AND revision=?",
            (count, self._db._get_current_utc_timestamp_iso(), epoch.client_id, epoch.owner_namespace_id,
             epoch.closed_epoch, epoch.revision),
        ).rowcount
        if changed != 1:
            raise NativeForkStoreError("native_erasure_phase_stale")


    def _chat_log_rows(self, *, limit: int, conn: Any) -> list[Any]:
        """Find owned history without relying on a surviving chat graph."""
        client_id = self._db.client_id
        if self._db.backend_type == BackendType.POSTGRESQL:
            return conn.execute(
                "SELECT change_id FROM sync_log WHERE client_id=? AND entity IN ('messages','conversations') "
                "ORDER BY change_id LIMIT ?",
                (client_id, limit),
            ).fetchall()

        # Older SQLite message writers also recorded a writer alias. Their
        # historical parent conversation supplies ownership after hard purge.
        parent = (
            "parent.entity='conversations' AND parent.entity_id="
            "CASE WHEN json_valid(log.payload) THEN json_extract(log.payload,'$.conversation_id') END"
        )
        historical_owner = f"EXISTS (SELECT 1 FROM sync_log parent WHERE {parent} AND parent.client_id=?)"  # nosec B608 - fixed parent predicate.
        historical_other = f"EXISTS (SELECT 1 FROM sync_log parent WHERE {parent} AND parent.client_id<>?)"  # nosec B608 - fixed parent predicate.
        macro_writer = f"chat_macro:{client_id}"
        if conn.execute(
            "SELECT 1 FROM sync_log log WHERE log.entity='messages' AND log.client_id NOT IN (?,?) AND "
            + historical_owner + " AND " + historical_other + " LIMIT 1",  # nosec B608 - fixed predicates.
            (client_id, macro_writer, client_id, client_id),
        ).fetchone() is not None:
            raise NativeForkStoreError("native_ownership_repair_required")
        messages = conn.execute(
            "SELECT log.change_id FROM sync_log log WHERE log.entity='messages' "
            "AND (log.client_id IN (?,?) OR " + historical_owner + ") ORDER BY log.change_id LIMIT ?",  # nosec B608 - fixed predicate.
            (client_id, macro_writer, client_id, limit),
        ).fetchall()
        if messages:
            return messages
        return conn.execute(
            "SELECT change_id FROM sync_log WHERE client_id=? AND entity='conversations' ORDER BY change_id LIMIT ?",
            (client_id, limit),
        ).fetchall()

    @staticmethod
    def _macro_run_rows(epoch: ChatErasureEpoch, *, limit: int, conn: Any) -> list[Any]:
        return conn.execute(
            "SELECT run_id FROM chat_macro_runs WHERE user_id=? AND erased_epoch IS NULL ORDER BY run_id LIMIT ?",
            (epoch.client_id, limit),
        ).fetchall()

    def redact_local_chat_content(self, closed_epoch: int, *, limit: int, conn: Any) -> int:
        """Sweep historical chat log rows and terminalize exact owned macro runs."""
        from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository

        self._validate_limit(limit)
        epoch = self._settlement_epoch(closed_epoch, phase="redact_local", conn=conn)
        if conn.execute("SELECT 1 FROM conversations WHERE client_id=? LIMIT 1", (epoch.client_id,)).fetchone():
            raise NativeForkStoreError("native_erasure_incomplete")
        logs = self._chat_log_rows(limit=limit, conn=conn)
        if logs:
            for row in logs:
                conn.execute("DELETE FROM sync_log WHERE change_id=?", (row["change_id"],))
            return len(logs)
        macros = ChatMacroRepository(self._db)
        macros._qualify(conn)
        runs = self._macro_run_rows(epoch, limit=limit, conn=conn)
        for row in runs:
            macros.mark_run_erased(row["run_id"], closed_epoch=closed_epoch, conn=conn)
        return len(runs)

    def _require_local_content_erased(self, epoch: ChatErasureEpoch, *, conn: Any) -> None:
        from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository

        ChatMacroRepository(self._db)._qualify(conn)
        if self._chat_log_rows(limit=1, conn=conn) or self._macro_run_rows(epoch, limit=1, conn=conn):
            raise NativeForkStoreError("native_erasure_incomplete")
        if conn.execute(
            "SELECT 1 FROM chat_macro_run_branches b LEFT JOIN chat_macro_runs r ON r.run_id=b.run_id "
            "WHERE r.run_id IS NULL OR r.user_id=? LIMIT 1", (epoch.client_id,),
        ).fetchone() is not None:
            raise NativeForkStoreError("native_erasure_incomplete")

    def require_local_content_redacted(self, closed_epoch: int, *, conn: Any) -> None:
        """Gate phase advancement on the current owner chat-copy inventories."""
        epoch = self._settlement_epoch(closed_epoch, phase="redact_local", conn=conn)
        self._require_local_content_erased(epoch, conn=conn)

    def _list_candidates(
        self, closed_epoch: int, *, limit: int, phase: str, conn: Any,
    ) -> tuple[ChatErasureCandidate, ...]:
        from tldw_Server_API.app.core.Chat.native_fork_projection import (
            AuthorizedNativeOwner,
            native_asset_retention_request_digest,
        )
        from tldw_Server_API.app.core.Chat.native_fork_schemas import NativeAssetRetentionRequestV1
        from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import NativeQuotaOwner

        self._validate_limit(limit)
        self._require_settlement_catalog(conn=conn)
        epoch = self._settlement_epoch(closed_epoch, phase=phase, conn=conn)
        self._require_operation_provenance(epoch, conn=conn)
        self._require_no_live_claims(conn=conn)
        needs_reclaim = phase == "settle_assets"
        remaining = "c.state<>'discarded'" if needs_reclaim else """
            NOT EXISTS (SELECT 1 FROM native_chat_erasure_settlements s WHERE s.client_id=c.client_id
                AND s.candidate_id=c.candidate_id AND s.attempt_generation=c.attempt_generation
                AND s.owner_namespace_id=o.admission_namespace_id AND s.closed_epoch=?
                AND s.physical_erased AND s.quota_erased)
        """
        params = (epoch.client_id, limit) if needs_reclaim else (epoch.client_id, closed_epoch, limit)
        rows = conn.execute(
            """SELECT c.candidate_id,c.attempt_generation,c.state,c.owner_key,o.operation_kind,o.operation_id,
                      o.owner_key AS operation_owner,o.request_digest,o.canonical_request_json,o.scope_type,
                      o.workspace_id,t.host_id,t.physical_registration_json,t.blocker_code,q.quota_owner_json
               FROM native_chat_asset_candidates c JOIN native_chat_operations o
                 ON o.client_id=c.client_id AND o.operation_kind=c.operation_kind AND o.operation_id=c.operation_id
               LEFT JOIN native_chat_transfers t ON t.client_id=c.client_id AND t.candidate_id=c.candidate_id
                 AND t.attempt_generation=c.attempt_generation
               LEFT JOIN native_chat_quota_intents q ON q.client_id=c.client_id AND q.candidate_id=c.candidate_id
                 AND q.intent_kind='reserve'
               WHERE c.client_id=? AND """ + remaining + " ORDER BY c.candidate_id LIMIT ?",  # nosec B608 - fixed phase predicates.
            params,
        ).fetchall()
        candidates = []
        for row in rows:
            if row["blocker_code"] is not None:
                raise NativeForkStoreError("native_storage_identity_mismatch")
            try:
                request = NativeAssetRetentionRequestV1.model_validate_json(row["canonical_request_json"])
                owner = AuthorizedNativeOwner(epoch.client_id, row["operation_owner"], request.scope)
                quota_owner = NativeQuotaOwner(**json.loads(row["quota_owner_json"]))
                self._db.native_assets._quota_identity(owner, quota_owner)
                _identity(row["host_id"])
                _identity(row["candidate_id"])
                _counter(row["attempt_generation"], 1)
                if (
                    row["physical_registration_json"] is None
                    or row["operation_kind"] != request.operation_kind
                    or row["operation_id"] != request.operation_id
                    or row["owner_key"] != request.owner_key
                    or row["operation_owner"] != request.owner_key
                    or row["scope_type"] != request.scope.kind
                    or row["workspace_id"] != request.scope.workspace_id
                    or row["request_digest"] != request.request_digest
                    or native_asset_retention_request_digest(request) != request.request_digest
                ):
                    raise ValueError
            except (TypeError, ValueError, KeyError, RecursionError):
                raise NativeForkStoreError("native_ownership_repair_required") from None
            candidates.append(ChatErasureCandidate(
                row["candidate_id"], row["attempt_generation"], row["state"], owner, row["operation_kind"],
                row["operation_id"], row["request_digest"], request, quota_owner, row["host_id"],
            ))
        return tuple(candidates)

    def list_candidates_to_reclaim(
        self, closed_epoch: int, *, limit: int, conn: Any,
    ) -> tuple[ChatErasureCandidate, ...]:
        """Detach one page of unclaimed, sealed candidates before physical work."""
        return self._list_candidates(closed_epoch, limit=limit, phase="settle_assets", conn=conn)

    def list_candidates_to_redact(
        self, closed_epoch: int, *, limit: int, conn: Any,
    ) -> tuple[ChatErasureCandidate, ...]:
        """Detach one page of discarded candidates still missing terminal evidence."""
        return self._list_candidates(closed_epoch, limit=limit, phase="redact_settled", conn=conn)

    def require_assets_reclaimed(self, closed_epoch: int, *, conn: Any) -> None:
        """Require durable reclamation and released quota before terminal metadata work."""
        epoch = self._settlement_epoch(closed_epoch, phase="settle_assets", conn=conn)
        self._require_operation_provenance(epoch, conn=conn)
        self._require_no_live_claims(conn=conn)
        if conn.execute(
            """SELECT 1 FROM native_chat_asset_candidates c WHERE c.client_id=? AND
               (c.state<>'discarded' OR NOT EXISTS (SELECT 1 FROM native_chat_transfers t
                 WHERE t.client_id=c.client_id AND t.candidate_id=c.candidate_id
                 AND t.attempt_generation=c.attempt_generation AND t.blocker_code IS NULL
                 AND t.physical_registration_json IS NOT NULL AND t.removal_proof_json IS NOT NULL
                 AND t.release_ack_json IS NOT NULL)) LIMIT 1""",
            (epoch.client_id,),
        ).fetchone() is not None:
            raise NativeForkStoreError("native_erasure_incomplete")

    def _require_settled_graph_erased(self, epoch: ChatErasureEpoch, *, conn: Any) -> None:
        self._require_operation_provenance(epoch, conn=conn)
        if conn.execute(
            """SELECT 1 WHERE EXISTS (SELECT 1 FROM conversations WHERE client_id=?)
                OR EXISTS (SELECT 1 FROM messages WHERE client_id IN (?,?))
                OR EXISTS (SELECT 1 FROM native_chat_operations WHERE client_id=?)
                OR EXISTS (SELECT 1 FROM native_chat_asset_candidates WHERE client_id=?)
                OR EXISTS (SELECT 1 FROM native_chat_asset_claims WHERE client_id=?)
                OR EXISTS (SELECT 1 FROM native_chat_asset_references WHERE client_id=?)
                OR EXISTS (SELECT 1 FROM native_chat_quota_intents WHERE client_id=?)
                OR EXISTS (SELECT 1 FROM native_chat_transfers WHERE client_id=?)
                OR EXISTS (SELECT 1 FROM native_chat_cleanup_work WHERE client_id=? AND owner_namespace_id=?
                    AND kind='candidate_generation' AND state<>'verified')
                OR EXISTS (SELECT 1 FROM native_chat_erasure_settlements WHERE client_id=? AND closed_epoch=?
                    AND (owner_namespace_id<>? OR NOT physical_erased OR NOT quota_erased))""",
            (epoch.client_id, epoch.client_id, f"chat_macro:{epoch.client_id}") + (epoch.client_id,) * 7 + (
                epoch.owner_namespace_id, epoch.client_id, epoch.closed_epoch, epoch.owner_namespace_id,
            ),
        ).fetchone() is not None:
            raise NativeForkStoreError("native_erasure_incomplete")
        if self._db.backend_type == BackendType.SQLITE:
            self._require_no_sqlite_fts_postings(epoch.client_id, conn=conn)

    def require_settled_graph_redacted(self, closed_epoch: int, *, conn: Any) -> None:
        """Require no native graph or tentative settlement left in this bound phase."""
        epoch = self._settlement_epoch(closed_epoch, phase="redact_settled", conn=conn)
        self._require_settled_graph_erased(epoch, conn=conn)

    def verify_epoch_ready(self, closed_epoch: int, *, conn: Any) -> None:
        """Recheck the owner-scoped ChaCha inventories in the completion transaction."""
        epoch = self._verification_epoch(closed_epoch, conn=conn)
        self._require_settled_graph_erased(epoch, conn=conn)
        self._require_local_content_erased(epoch, conn=conn)

    def _verification_epoch(self, closed_epoch: int, *, conn: Any) -> ChatErasureEpoch:
        epoch, owner = self._bound_settlement_epoch(closed_epoch, conn=conn)
        if (
            owner["state"] != "erasing" or owner["admission_epoch"] != closed_epoch
            or epoch.phase not in ("verify", "verified")
        ):
            raise NativeForkStoreError("native_erasure_phase_stale")
        self._require_erasure_graph_catalog(conn=conn)
        return epoch

    def list_settlement_proofs(
        self, closed_epoch: int, *, after_candidate_id: str, limit: int, conn: Any,
    ) -> tuple[ErasedAssetReceipt, ...]:
        """Page retained same-epoch receipts for the adapter's external proof recheck."""
        if after_candidate_id != "":
            _identity(after_candidate_id)
        self._validate_limit(limit)
        epoch = self._verification_epoch(closed_epoch, conn=conn)
        rows = conn.execute(
            "SELECT * FROM native_chat_erasure_settlements WHERE client_id=? AND owner_namespace_id=? "
            "AND closed_epoch=? AND candidate_id>? ORDER BY candidate_id LIMIT ?",
            (epoch.client_id, epoch.owner_namespace_id, closed_epoch, after_candidate_id, limit),
        ).fetchall()
        return tuple(self._settlement_receipt(row) for row in rows)

    def _require_settlement_catalog(self, *, conn: Any) -> None:
        from .native_catalog_convergence import qualify_chat_catalogs

        self._db.native_forks._require_active_transaction(conn)
        qualify_chat_catalogs(
            conn, postgres=self._db.backend_type == BackendType.POSTGRESQL, require_erasure=True, require_settlement=True,
        )

    def _bound_settlement_epoch(self, closed_epoch: int, *, conn: Any) -> tuple[ChatErasureEpoch, Any]:
        """Lock the owner and require durable request authority for the original epoch."""
        owner = self._lock(conn=conn)
        epoch = self.get_epoch_or_none(closed_epoch, conn=conn)
        if epoch is None:
            raise NativeForkStoreError("native_erasure_epoch_missing")
        if owner["owner_namespace_id"] != epoch.owner_namespace_id:
            raise NativeForkStoreError("native_owner_namespace_stale")
        if conn.execute(
            "SELECT 1 FROM native_chat_erasure_requests WHERE client_id=? AND owner_namespace_id=? AND closed_epoch=?",
            (epoch.client_id, epoch.owner_namespace_id, closed_epoch),
        ).fetchone() is None:
            raise NativeForkStoreError("native_erasure_phase_stale")
        return epoch, owner

    def _require_erasure_graph_catalog(self, *, conn: Any) -> None:
        """Keep phase inventory queries on the configured permanent relations."""
        if self._db.backend_type == BackendType.POSTGRESQL:
            query = (
                "SELECT 1 FROM pg_class WHERE relnamespace=pg_my_temp_schema() AND relname IN "
                "('conversations','messages','workspaces','sync_log')"
            )
        else:
            query = (
                "SELECT 1 FROM temp.sqlite_master WHERE lower(name) IN "
                "('conversations','messages','workspaces','sync_log','conversations_fts','messages_fts')"
            )
        if conn.execute(query).fetchone() is not None:
            raise NativeForkStoreError("native_erasure_catalog_unqualified")
        if self._db.backend_type == BackendType.SQLITE:
            self._require_sqlite_fts_delete_catalog(conn=conn)

    @staticmethod
    def _require_sqlite_fts_delete_catalog(*, conn: Any) -> None:
        """Require the deployed external-content cleanup triggers on the actual connection."""
        from .sqlite_schema import CHAT_FTS_DELETE_TRIGGERS

        for table, expected in CHAT_FTS_DELETE_TRIGGERS.items():
            trigger = conn.execute(
                "SELECT sql FROM main.sqlite_master WHERE type='trigger' AND name=? AND tbl_name=?",
                (f"{table}_ad", table),
            ).fetchone()
            if trigger is None or "".join(trigger["sql"].casefold().split()) != "".join(expected.casefold().split()):
                raise NativeForkStoreError("native_erasure_catalog_unqualified")

    @staticmethod
    def _require_no_sqlite_fts_postings(client_id: str, *, conn: Any) -> None:
        """Reject owned postings and historical postings whose original graph is gone."""
        for table in ("conversations", "messages"):
            conn.execute(f"CREATE VIRTUAL TABLE temp.native_erasure_fts_inventory USING fts5vocab(main,{table}_fts,instance)")
            try:
                if conn.execute(
                    "SELECT 1 FROM temp.native_erasure_fts_inventory p "
                    f"LEFT JOIN main.{table} source ON source.rowid=p.doc "  # nosec B608 - fixed FTS content tables.
                    "WHERE source.rowid IS NULL OR source.client_id IN (?,?) LIMIT 1", (client_id, f"chat_macro:{client_id}"),
                ).fetchone() is not None:
                    raise NativeForkStoreError("native_erasure_fts_incomplete")
            finally:
                conn.execute("DROP TABLE temp.native_erasure_fts_inventory")

    def _settlement_epoch(self, closed_epoch: int, *, conn: Any, phase: str | None = None) -> ChatErasureEpoch:
        epoch, owner = self._bound_settlement_epoch(closed_epoch, conn=conn)
        if (
            owner["state"] != "erasing"
            or owner["admission_epoch"] != closed_epoch
            or epoch.phase in {"verified", "reopened"}
            or (phase is not None and epoch.phase != phase)
        ):
            raise NativeForkStoreError("native_erasure_phase_stale")
        self._require_erasure_graph_catalog(conn=conn)
        return epoch

    def _get_settlement(
        self, epoch: ChatErasureEpoch, candidate_id: str, attempt_generation: int, *, conn: Any,
    ) -> ErasedAssetReceipt | None:
        row = conn.execute(
            "SELECT * FROM native_chat_erasure_settlements WHERE client_id=? AND owner_namespace_id=? "
            "AND closed_epoch=? AND candidate_id=? AND attempt_generation=?",
            (epoch.client_id, epoch.owner_namespace_id, epoch.closed_epoch, candidate_id, attempt_generation),
        ).fetchone()
        return self._settlement_receipt(row) if row is not None else None

    @staticmethod
    def _settlement_receipt(row: Any) -> ErasedAssetReceipt:
        return ErasedAssetReceipt(
            ErasedAssetIdentity(**{
                field: tuple(json.loads(row["pool_ids_json"])) if field == "pool_ids" else row[field]
                for field in ErasedAssetIdentity.__dataclass_fields__
            }),
            bool(row["physical_erased"]), bool(row["quota_erased"]), row["receipt_version"],
        )

    def get_settlement(
        self, closed_epoch: int, candidate_id: str, attempt_generation: int, *, conn: Any,
    ) -> ErasedAssetReceipt | None:
        """Read the content-free acknowledgement, including after graph removal."""
        _identity(candidate_id)
        _counter(attempt_generation, 1)
        return self._get_settlement(self.get_epoch(closed_epoch, conn=conn), candidate_id, attempt_generation, conn=conn)

    def read_registered_asset_settlement(
        self, owner: AuthorizedNativeOwner, *, closed_epoch: int, candidate_id: str,
        attempt_generation: int, conn: Any,
    ) -> NativeAssetSettlementSource:
        """Resolve the exact discarded transfer or its completed content-free receipt."""
        from tldw_Server_API.app.core.Chat.native_fork_projection import (
            AuthorizedNativeOwner,
            native_asset_retention_request_digest,
        )
        from tldw_Server_API.app.core.Chat.native_fork_schemas import NativeAssetRetentionRequestV1

        from .native_chat_asset_store import NativeRetentionStorage

        _identity(candidate_id)
        _counter(attempt_generation, 1)
        _counter(closed_epoch, 1)
        if not isinstance(owner, AuthorizedNativeOwner) or owner.client_id != self._db.client_id:
            raise NativeForkStoreError("operation_owner_mismatch")
        self._require_settlement_catalog(conn=conn)

        key = (owner.client_id, candidate_id)
        target_query = (
            "SELECT operation_kind,operation_id,attempt_generation FROM native_chat_asset_candidates "
            "WHERE client_id=? AND candidate_id=?"
        )
        target = conn.execute(target_query, key).fetchone()
        operation = None
        if target is not None:
            if target["attempt_generation"] != attempt_generation:
                raise NativeForkStoreError("stale_reclamation")
            operation = self._db.native_forks._row(owner, target["operation_kind"], target["operation_id"], conn=conn)

        epoch, lifecycle = self._bound_settlement_epoch(closed_epoch, conn=conn)
        receipt = self._get_settlement(epoch, candidate_id, attempt_generation, conn=conn)
        complete = receipt is not None and receipt.physical_erased and receipt.quota_erased
        if epoch.phase == "redact_settled" or (complete and epoch.phase == "verify"):
            allowed = lifecycle["state"] == "erasing" and lifecycle["admission_epoch"] == closed_epoch
        else:
            allowed = complete and epoch.phase in {"verified", "reopened"} and lifecycle["admission_epoch"] >= closed_epoch
        if not allowed:
            raise NativeForkStoreError("native_erasure_phase_stale")

        if operation is None:
            if (
                not complete or receipt is None
                or conn.execute(target_query, key).fetchone() is not None
                or conn.execute(
                    "SELECT 1 FROM native_chat_transfers WHERE client_id=? AND candidate_id=?", key,
                ).fetchone() is not None
                or receipt.identity.quota_reservation_key != candidate_id
                or receipt.identity.pool_ids[0] != receipt.identity.user_pool_id
            ):
                raise NativeForkStoreError("native_asset_settlement_mismatch")
            return NativeAssetSettlementSource(receipt.identity, receipt, None, None, None)

        if (
            operation["operation_kind"] != "native_asset_retention_v1"
            or operation["admission_namespace_id"] != epoch.owner_namespace_id
            or type(operation["admission_epoch"]) is not int
            or not 0 <= operation["admission_epoch"] < closed_epoch
        ):
            raise NativeForkStoreError("native_asset_settlement_mismatch")

        original = conn.execute(
            "SELECT quota_user_id,quota_user_pool_id,authority_snapshot_json,release_ack_json "
            "FROM native_chat_transfers WHERE client_id=? AND candidate_id=? AND attempt_generation=?",
            (*key, attempt_generation),
        ).fetchone()
        if original is None:
            raise NativeForkStoreError("native_asset_settlement_mismatch")
        try:
            subject = FrozenChatSubject(
                original["quota_user_id"], original["quota_user_pool_id"], owner.client_id, epoch.owner_namespace_id,
            )
            storage = NativeRetentionStorage.from_release(subject, original["authority_snapshot_json"], original["release_ack_json"])
            request = NativeAssetRetentionRequestV1.model_validate_json(operation["canonical_request_json"])
            if (
                request.operation_id != operation["operation_id"]
                or request.request_digest != operation["request_digest"]
                or request.request_digest != native_asset_retention_request_digest(request)
            ):
                raise ValueError
        except (KeyError, TypeError, ValueError, RecursionError):
            raise NativeForkStoreError("native_asset_settlement_mismatch") from None

        transfer = self._db.native_assets.read_registered_retention_reclamation(
            owner, request, attempt_generation, candidate_id, storage, conn=conn,
        )
        if transfer["state"] != "discarded":
            raise NativeForkStoreError("native_asset_settlement_mismatch")
        identity = ErasedAssetIdentity(
            owner.client_id, epoch.owner_namespace_id, candidate_id, attempt_generation, transfer["quota_reservation_key"],
            subject.user_pool_id, tuple(json.loads(transfer["original_quota_json"])["pool_ids"]),
            storage.authority.authority_id, storage.authority.root_generation, storage.authority.host_id,
            transfer["storage_namespace_id"], transfer["upload_id"],
        )
        if receipt is not None and (receipt.identity != identity or not receipt.physical_erased):
            raise NativeForkStoreError("native_asset_settlement_mismatch")
        return NativeAssetSettlementSource(identity, receipt, transfer, storage.authority, storage.quota_owner)

    def record_settlement(self, receipt: ErasedAssetReceipt, *, closed_epoch: int, conn: Any) -> None:
        """Monotonically acknowledge the exact discarded transfer in its bound owner epoch."""
        if not isinstance(receipt, ErasedAssetReceipt) or not receipt.physical_erased:
            raise NativeForkStoreError("native_asset_settlement_incomplete")
        self._require_settlement_catalog(conn=conn)
        epoch = self._settlement_epoch(closed_epoch, conn=conn)
        identity = receipt.identity
        if (identity.client_id, identity.owner_namespace_id) != (epoch.client_id, epoch.owner_namespace_id):
            raise NativeForkStoreError("native_asset_settlement_mismatch")
        candidate = (identity.client_id, identity.candidate_id, identity.attempt_generation)
        previous = self._get_settlement(epoch, identity.candidate_id, identity.attempt_generation, conn=conn)
        if previous is not None:
            if previous.identity != identity:
                raise NativeForkStoreError("native_asset_settlement_mismatch")
            if previous.quota_erased or not receipt.quota_erased:
                return
        transfer = conn.execute(
            """SELECT t.* FROM native_chat_transfers t JOIN native_chat_asset_candidates c
               ON c.client_id=t.client_id AND c.candidate_id=t.candidate_id AND c.attempt_generation=t.attempt_generation
               JOIN native_chat_operations o
               ON o.client_id=c.client_id AND o.operation_kind=c.operation_kind AND o.operation_id=c.operation_id
               WHERE t.client_id=? AND t.candidate_id=? AND t.attempt_generation=?
                 AND c.state='discarded' AND c.storage_namespace_id=t.storage_namespace_id AND c.upload_id=t.upload_id
                 AND o.admission_namespace_id=? AND o.admission_epoch < ? AND t.blocker_code IS NULL
                 AND t.physical_registration_json IS NOT NULL AND t.removal_proof_json IS NOT NULL
                 AND NOT EXISTS (SELECT 1 FROM native_chat_asset_claims a WHERE a.client_id=c.client_id
                                 AND a.candidate_id=c.candidate_id AND a.state='live')""",
            (*candidate, epoch.owner_namespace_id, closed_epoch),
        ).fetchone()
        try:
            if transfer is None or (
                str(transfer["quota_user_id"]), transfer["quota_user_pool_id"], transfer["quota_reservation_key"],
                transfer["physical_authority_id"], transfer["root_generation"], transfer["host_id"],
                transfer["storage_namespace_id"], transfer["upload_id"],
            ) != (
                identity.client_id, identity.user_pool_id, identity.quota_reservation_key,
                identity.authority_id, identity.root_generation, identity.host_id, identity.namespace_id, identity.upload_id,
            ):
                raise ValueError
            release = json.loads(transfer["release_ack_json"])
            if release["state"] != "released" or tuple(release["pool_ids"]) != identity.pool_ids:
                raise ValueError
        except (ValueError, TypeError, KeyError, RecursionError):
            raise NativeForkStoreError("native_asset_settlement_mismatch") from None
        stamp = self._db._get_current_utc_timestamp_iso()
        key = (epoch.client_id, epoch.owner_namespace_id, closed_epoch, identity.candidate_id, identity.attempt_generation)
        if previous is not None:
            changed = conn.execute(
                "UPDATE native_chat_erasure_settlements SET quota_erased=?,updated_at=? WHERE client_id=? "
                "AND owner_namespace_id=? AND closed_epoch=? AND candidate_id=? AND attempt_generation=? AND NOT quota_erased",
                (True, stamp, *key),
            ).rowcount
        else:
            changed = conn.execute(
                """INSERT INTO native_chat_erasure_settlements (
                       client_id,owner_namespace_id,closed_epoch,candidate_id,attempt_generation,
                       quota_reservation_key,user_pool_id,pool_ids_json,authority_id,root_generation,host_id,
                       namespace_id,upload_id,physical_erased,quota_erased,receipt_version,created_at,updated_at
                   ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (*key, identity.quota_reservation_key, identity.user_pool_id, json.dumps(identity.pool_ids, separators=(",", ":")),
                 identity.authority_id, identity.root_generation, identity.host_id, identity.namespace_id, identity.upload_id,
                 receipt.physical_erased, receipt.quota_erased, receipt.receipt_version, stamp, stamp),
            ).rowcount
        if changed != 1:
            raise NativeForkStoreError("native_asset_settlement_mismatch")

    def redact_settled_operations(self, closed_epoch: int, *, limit: int, conn: Any) -> int:
        """Lock eligible operations before taking the closed owner row and redacting their graph."""
        _counter(limit, 1)
        if limit > 1000:
            raise ValueError("native_asset_settlement_limit")
        self._require_settlement_catalog(conn=conn)
        epoch = self.get_epoch_or_none(closed_epoch, conn=conn)
        if epoch is None:
            raise NativeForkStoreError("native_erasure_epoch_missing")
        lock = " FOR UPDATE OF o" if self._db.backend_type == BackendType.POSTGRESQL else ""
        operations = conn.execute(
            """SELECT o.operation_kind,o.operation_id FROM native_chat_operations o
               WHERE o.client_id=? AND o.admission_namespace_id=? AND o.admission_epoch < ?
                 AND (o.state<>'preparing' OR EXISTS (SELECT 1 FROM native_chat_asset_candidates c
                        WHERE c.client_id=o.client_id AND c.operation_kind=o.operation_kind AND c.operation_id=o.operation_id))
                 AND NOT EXISTS (SELECT 1 FROM native_chat_asset_candidates c
                     WHERE c.client_id=o.client_id AND c.operation_kind=o.operation_kind AND c.operation_id=o.operation_id
                       AND (c.state!='discarded' OR NOT EXISTS (SELECT 1 FROM native_chat_erasure_settlements s
                           WHERE s.client_id=c.client_id AND s.candidate_id=c.candidate_id
                           AND s.attempt_generation=c.attempt_generation AND s.closed_epoch=?
                           AND s.owner_namespace_id=o.admission_namespace_id AND s.physical_erased AND s.quota_erased)
                           OR NOT EXISTS (SELECT 1 FROM native_chat_transfers t
                               WHERE t.client_id=c.client_id AND t.candidate_id=c.candidate_id
                               AND t.attempt_generation=c.attempt_generation AND t.blocker_code IS NULL)
                           OR EXISTS (SELECT 1 FROM native_chat_asset_claims a WHERE a.client_id=c.client_id
                               AND a.candidate_id=c.candidate_id AND a.state='live')))
                 AND NOT EXISTS (SELECT 1 FROM conversations h WHERE h.client_id=o.client_id
                     AND (h.id=o.child_conversation_id OR (h.native_creation_operation_kind=o.operation_kind
                          AND h.native_creation_operation_id=o.operation_id)))
                 AND NOT EXISTS (SELECT 1 FROM native_chat_asset_claims a WHERE a.client_id=o.client_id
                     AND a.conversation_id=o.child_conversation_id AND a.state='live')
               ORDER BY o.operation_kind,o.operation_id LIMIT ?""" + lock,  # nosec B608 - fixed backend-only lock.
            (epoch.client_id, epoch.owner_namespace_id, closed_epoch, closed_epoch, limit),
        ).fetchall()
        self._settlement_epoch(closed_epoch, phase="redact_settled", conn=conn)
        stamp = self._db._get_current_utc_timestamp_iso()
        conn.execute("SAVEPOINT native_redact_settled")
        try:
            for operation in operations:
                key = (epoch.client_id, operation["operation_kind"], operation["operation_id"])
                conn.execute(
                    "INSERT INTO native_chat_erased_keys (client_id,operation_kind,operation_id,created_at) VALUES (?,?,?,?) "
                    "ON CONFLICT (client_id,operation_kind,operation_id) DO NOTHING",
                    (*key, stamp),
                )
                candidates = conn.execute(
                    "SELECT candidate_id,attempt_generation FROM native_chat_asset_candidates "
                    "WHERE client_id=? AND operation_kind=? AND operation_id=?", key,
                ).fetchall()
                for row in candidates:
                    target = (epoch.client_id, row["candidate_id"])
                    conn.execute(
                        "DELETE FROM native_chat_asset_references WHERE client_id=? AND claim_id IN "
                        "(SELECT claim_id FROM native_chat_asset_claims WHERE client_id=? AND candidate_id=? AND state='released')",
                        (epoch.client_id, *target),
                    )
                    conn.execute("DELETE FROM native_chat_asset_claims WHERE client_id=? AND candidate_id=? AND state='released'", target)
                    conn.execute("DELETE FROM native_chat_quota_intents WHERE client_id=? AND candidate_id=?", target)
                    generation_key = (*target, row["attempt_generation"])
                    # Physical rechecks may report drift after the operation was selected.
                    removed = conn.execute(
                        "DELETE FROM native_chat_transfers "
                        "WHERE client_id=? AND candidate_id=? AND attempt_generation=? AND blocker_code IS NULL",
                        generation_key,
                    ).rowcount
                    if removed != 1:
                        raise NativeForkStoreError("native_asset_settlement_mismatch")
                    removed = conn.execute(
                        "DELETE FROM native_chat_asset_candidates WHERE client_id=? AND candidate_id=? AND attempt_generation=?",
                        generation_key,
                    ).rowcount
                    if removed != 1:
                        raise NativeForkStoreError("native_asset_settlement_mismatch")
                    conn.execute(
                        "UPDATE native_chat_cleanup_work SET state='verified',blocker_code=NULL,next_attempt_at=NULL,updated_at=? "
                        "WHERE client_id=? AND owner_namespace_id=? AND kind='candidate_generation' "
                        "AND candidate_id=? AND attempt_generation=? AND state<>'verified'",
                        (stamp, epoch.client_id, epoch.owner_namespace_id, row["candidate_id"], row["attempt_generation"]),
                    )
                removed = conn.execute(
                    "DELETE FROM native_chat_operations WHERE client_id=? AND operation_kind=? AND operation_id=?", key,
                ).rowcount
                if removed != 1:
                    raise NativeForkStoreError("native_asset_settlement_mismatch")
            inline = conn.execute(
                "SELECT claim_id FROM native_chat_asset_claims a WHERE a.client_id=? AND a.candidate_id IS NULL "
                "AND a.state='released' AND NOT EXISTS (SELECT 1 FROM conversations c WHERE c.client_id=a.client_id "
                "AND c.id=a.conversation_id) ORDER BY a.claim_id LIMIT ?",
                (epoch.client_id, limit - len(operations)),
            ).fetchall()
            for claim in inline:
                key = (epoch.client_id, claim["claim_id"])
                conn.execute("DELETE FROM native_chat_asset_references WHERE client_id=? AND claim_id=?", key)
                conn.execute("DELETE FROM native_chat_asset_claims WHERE client_id=? AND claim_id=?", key)
        except BaseException:
            conn.execute("ROLLBACK TO SAVEPOINT native_redact_settled")
            conn.execute("RELEASE SAVEPOINT native_redact_settled")
            raise
        else:
            conn.execute("RELEASE SAVEPOINT native_redact_settled")
        return len(operations) + len(inline)
