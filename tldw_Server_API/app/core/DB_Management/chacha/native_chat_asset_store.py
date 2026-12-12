"""Generation-bound native asset candidate reservations; no byte I/O."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.Chat.native_fork_schemas import (
    NativeAssetContextUpdateV1,
    NativeAssetContextV1,
    NativeAssetManifestEntryV1,
    NativeAssetRetentionRequestV1,
)
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.Storage.native_storage_authority import (
    NativeStorageAuthority,
    native_authority_snapshot_json,
)
from tldw_Server_API.app.core.Sync_Contracts.blob_keys import namespace_storage_key

from .native_fork_store import NativeForkStoreError
from .native_ownership_types import NativeAdmission

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import (
        NativeQuotaOwner,
        NativeQuotaReservation,
    )


@dataclass(frozen=True)
class NativeCandidate:
    """Receipt for one immutable byte candidate in the owning transaction."""

    candidate_id: str
    generation: int
    state: str


@dataclass(frozen=True)
class NativeRetentionStorage:
    """Registered root and original quota subject read by trusted composition."""

    subject: FrozenChatSubject
    authority: NativeStorageAuthority
    quota_owner: NativeQuotaOwner

    @classmethod
    def from_release(
        cls, subject: FrozenChatSubject, authority_snapshot: str, release_ack: str,
    ) -> NativeRetentionStorage:
        """Decode stored authority inputs for the exact reclamation proof check."""
        from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import NativeQuotaOwner

        fields = json.loads(authority_snapshot)
        fields["root"] = Path(fields["root"])
        authority = NativeStorageAuthority(**fields)
        if type(release_ack) is not str or not 1 <= len(release_ack) <= 4096:
            raise ValueError("native_asset_settlement_mismatch")
        quota_owner = NativeQuotaOwner(**json.loads(release_ack)["owner"])
        return cls(subject, authority, quota_owner)


@dataclass(frozen=True)
class NativeReclaimCandidate:
    """Exact descriptor for a candidate fenced from further adoption or writes."""

    candidate_id: str
    generation: int
    state: str
    namespace_id: str
    upload_id: str
    expected_hash: str
    size_bytes: int
    storage_key: str | None


@dataclass(frozen=True)
class NativeReleasedCandidates:
    """Exact candidate generations that no longer have live claims."""

    candidates: tuple[tuple[str, int], ...]


class NativeQuotaReleasePendingError(ValueError):
    """Removed bytes retain their accounting fence until original authority settles."""


class NativeChatAssetStore:
    """Lock the operation before accepting an attempt's candidate identity."""

    def __init__(self, db: CharactersRAGDB) -> None:
        self._db = db

    def _require_live_attempt(
        self, owner: Any, kind: str, operation_id: str, request_digest: str,
        generation: int, now: datetime, *, conn: Any,
    ) -> datetime:
        """Lock and validate the one generation allowed to write candidate state."""
        if owner.client_id != self._db.client_id:
            raise ValueError("operation_owner_mismatch")
        if type(generation) is not int or generation < 1:
            raise ValueError("invalid_candidate_identity")
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("candidate_now_must_be_aware")
        now = now.astimezone(timezone.utc)
        operation = self._db.native_forks._row(owner, kind, operation_id, conn=conn)
        if operation is None:
            raise ValueError("operation_not_recorded")
        self._db.native_forks._check_identity(operation, owner, request_digest)
        self._db.native_forks._require_operation_admission(owner, operation, conn=conn)
        lease_text = operation["lease_expires_at"]
        if (operation["state"] != "preparing" or operation["attempt_generation"] != generation
                or not isinstance(lease_text, str)):
            raise ValueError("stale_attempt")
        try:
            expiry = datetime.fromisoformat(lease_text)
        except ValueError as exc:
            raise ValueError("operation_lease_invalid") from exc
        if expiry.tzinfo is None or expiry.utcoffset() is None or expiry.astimezone(timezone.utc) <= now:
            raise ValueError("stale_attempt")
        self._db.native_forks.lock_open_workspace(owner, conn=conn)
        return now

    def _candidate_row(self, client_id: str, candidate_id: str, *, conn: Any) -> Any:
        query = (
            "SELECT * FROM native_chat_asset_candidates WHERE client_id = ? AND candidate_id = ? FOR UPDATE"
            if self._db.backend_type == BackendType.POSTGRESQL else
            "SELECT * FROM native_chat_asset_candidates WHERE client_id = ? AND candidate_id = ?"
        )
        return conn.execute(query, (client_id, candidate_id)).fetchone()

    def reserve_candidate(
        self, owner: Any, kind: str, operation_id: str, request_digest: str,
        generation: int, candidate_id: str, namespace_id: str, upload_id: str,
        content_hash: str, size_bytes: int, mime_type: str, representation: str,
        *, now: datetime, conn: Any,
    ) -> NativeCandidate:
        """Reject stale workers before recording a candidate for external preparation."""
        row, _created = self._reserve_candidate(
            owner, kind, operation_id, request_digest, generation, candidate_id, namespace_id, upload_id,
            content_hash, size_bytes, mime_type, representation, now=now, conn=conn,
        )
        self.require_unregistered_candidate(owner.client_id, candidate_id, conn=conn)
        return NativeCandidate(candidate_id, generation, row["state"])

    def _reserve_candidate(
        self, owner: Any, kind: str, operation_id: str, request_digest: str,
        generation: int, candidate_id: str, namespace_id: str, upload_id: str,
        content_hash: str, size_bytes: int, mime_type: str, representation: str,
        *, now: datetime, conn: Any,
    ) -> tuple[Any, bool]:
        """Hold the existing lock order and report whether this transaction inserted the row."""
        if (not isinstance(generation, int) or isinstance(generation, bool) or generation < 1
                or any(not isinstance(value, str) or not 1 <= len(value) <= 256
                       for value in (candidate_id, namespace_id, upload_id))
                or not isinstance(content_hash, str)
                or re.fullmatch(r"[0-9a-f]{64}", content_hash) is None
                or not isinstance(size_bytes, int) or isinstance(size_bytes, bool) or size_bytes < 0
                or not isinstance(mime_type, str) or not 1 <= len(mime_type) <= 255
                or not isinstance(representation, str)
                or re.fullmatch(r"[a-z][a-z0-9_]{0,63}", representation) is None):
            raise ValueError("invalid_candidate_identity")
        now = self._require_live_attempt(owner, kind, operation_id, request_digest, generation, now, conn=conn)
        if self._db.backend_type == BackendType.POSTGRESQL:
            keys = {
                int.from_bytes(
                    hashlib.sha256(f"native_candidate_path\0{owner.client_id}\0{kind}\0{value}".encode()).digest()[:8],
                    "big",
                    signed=True,
                )
                for kind, value in (("namespace", namespace_id), ("upload", upload_id))
            }
            for key in sorted(keys):
                conn.execute("SELECT pg_advisory_xact_lock(?)", (key,)).fetchone()
        self._require_exclusive_paths(owner.client_id, candidate_id, namespace_id, upload_id, conn=conn)
        timestamp = now.isoformat()
        inserted = conn.execute(
            "INSERT INTO native_chat_asset_candidates "
            "(client_id, candidate_id, operation_kind, operation_id, owner_key, attempt_generation, "
            "storage_namespace_id, upload_id, expected_hash, expected_size_bytes, mime_type, "
            "representation, state, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'reserved', ?, ?) "
            "ON CONFLICT (client_id, candidate_id) DO NOTHING",
            (owner.client_id, candidate_id, kind, operation_id, owner.owner_key, generation,
             namespace_id, upload_id, content_hash, size_bytes, mime_type, representation,
             timestamp, timestamp),
        ).rowcount == 1
        row = self._candidate_row(owner.client_id, candidate_id, conn=conn)
        if row is None:
            raise RuntimeError("candidate_reservation_missing")
        expected = {
            "operation_kind": kind, "operation_id": operation_id, "owner_key": owner.owner_key,
            "attempt_generation": generation, "storage_namespace_id": namespace_id,
            "upload_id": upload_id, "expected_hash": content_hash, "expected_size_bytes": size_bytes,
            "mime_type": mime_type, "representation": representation,
        }
        if any(row[key] != value for key, value in expected.items()):
            raise ValueError("candidate_id_conflict")
        return row, inserted

    def reserve_retention_candidate(
        self,
        owner: Any,
        request: NativeAssetRetentionRequestV1,
        generation: int,
        *,
        reference_id: str,
        candidate_id: str,
        namespace_id: str,
        upload_id: str,
        size_bytes: int,
        mime_type: str,
        conn: Any,
        storage: NativeRetentionStorage | None = None,
    ) -> NativeCandidate:
        """Bind staging metadata to the original reviewed reference and live lease."""
        self._db.native_forks._require_active_transaction(conn)
        if not isinstance(request, NativeAssetRetentionRequestV1):
            raise ValueError("invalid_retention_request")
        request = NativeAssetRetentionRequestV1.model_validate(
            request.model_dump(mode="json")
        )
        conn.execute("SAVEPOINT native_retention_candidate")
        try:
            operation = self._db.native_forks._row(owner, request.operation_kind, request.operation_id, conn=conn)
            if operation is None:
                raise ValueError("operation_not_recorded")
            result = self._db.native_forks.reserve_retention_operation(
                owner, request, conn=conn
            )
            if result.state != "preparing":
                raise ValueError("retention_not_preparing")
            reference = next(
                (
                    item
                    for item in request.asset_manifest
                    if item.reference_id == reference_id
                ),
                None,
            )
            if (
                reference is None
                or reference.hash is None
                or reference.fidelity_disposition != "retained"
            ):
                raise ValueError("retention_reference_unavailable")
            row, created = self._reserve_candidate(
                owner,
                "native_asset_retention_v1",
                request.operation_id,
                request.request_digest,
                generation,
                candidate_id,
                namespace_id,
                upload_id,
                reference.hash,
                size_bytes,
                mime_type,
                reference.representation,
                now=datetime.now(timezone.utc),
                conn=conn,
            )
            if row["state"] not in {"reserved", "prepared"}:
                raise ValueError("retention_candidate_not_preparing")
            if storage is None:
                self.require_unregistered_candidate(owner.client_id, candidate_id, conn=conn)
            else:
                self._register_retention_transfer(
                    owner, request, operation["admission_namespace_id"], row, created, storage, conn=conn,
                )
            self._require_live_attempt(
                owner,
                "native_asset_retention_v1",
                request.operation_id,
                request.request_digest,
                generation,
                datetime.now(timezone.utc),
                conn=conn,
            )
            conn.execute("RELEASE SAVEPOINT native_retention_candidate")
            return NativeCandidate(candidate_id, generation, row["state"])
        except BaseException:
            conn.execute("ROLLBACK TO SAVEPOINT native_retention_candidate")
            conn.execute("RELEASE SAVEPOINT native_retention_candidate")
            raise

    def _register_retention_transfer(
        self, owner: Any, request: NativeAssetRetentionRequestV1, owner_namespace_id: str,
        row: Any, created: bool, storage: NativeRetentionStorage, *, conn: Any,
    ) -> None:
        """Atomically bind the fresh candidate and pending quota intent to the ready snapshot."""
        if row["state"] != "reserved":
            raise ValueError("candidate_state_conflict")
        binding = self._retention_transfer_binding(owner, owner_namespace_id, row, request.request_digest, storage)
        candidate_id, generation = row["candidate_id"], row["attempt_generation"]
        if not created:
            original = self._registered_transfer_row(owner.client_id, candidate_id, generation, conn=conn)
            if original is None or any(original[key] != value for key, value in binding.items()):
                raise ValueError("native_transfer_conflict")
            self._require_registered_reserve_intent(owner, row, original, storage, conn=conn)
            return
        self.record_quota_reservation_intent(
            owner, request.operation_kind, request.operation_id, request.request_digest, candidate_id, generation,
            storage.quota_owner, conn=conn,
        )
        conn.execute(
            """INSERT INTO native_chat_transfers (
                client_id,candidate_id,attempt_generation,quota_user_id,quota_user_pool_id,
                physical_authority_id,root_generation,host_id,storage_namespace_id,upload_id,storage_key,
                quota_reservation_key,transfer_json,transfer_digest,authority_snapshot_json,authority_snapshot_digest,
                updated_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                binding["client_id"], candidate_id, generation, binding["quota_user_id"], binding["quota_user_pool_id"],
                binding["physical_authority_id"], binding["root_generation"], binding["host_id"],
                binding["storage_namespace_id"], binding["upload_id"], binding["storage_key"],
                binding["quota_reservation_key"], binding["transfer_json"], binding["transfer_digest"],
                binding["authority_snapshot_json"], binding["authority_snapshot_digest"],
                self._db.ctx.utc_now_iso(),
            ),
        )

    @staticmethod
    def _retention_transfer_binding(
        owner: Any, owner_namespace_id: str, row: Any, request_digest: str, storage: NativeRetentionStorage,
    ) -> dict[str, Any]:
        """Recompute immutable transfer fields from the same original candidate and authority."""
        from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject, execution_json

        if not isinstance(storage, NativeRetentionStorage):
            raise ValueError("native_storage_identity_mismatch")
        subject, authority = storage.subject, storage.authority
        if (
            not isinstance(subject, FrozenChatSubject)
            or not isinstance(authority, NativeStorageAuthority)
            or (subject.client_id, subject.owner_namespace_id) != (owner.client_id, owner_namespace_id)
            or (subject.user_id, subject.user_pool_id) != (authority.user_id, authority.user_pool_id)
        ):
            raise ValueError("native_storage_identity_mismatch")
        candidate_id, generation = row["candidate_id"], row["attempt_generation"]
        namespace_id, upload_id = row["storage_namespace_id"], row["upload_id"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,254}", upload_id):
            raise ValueError("invalid_native_upload_identity")
        storage_key = namespace_storage_key(namespace_id, "sha256:" + row["expected_hash"])
        authority_json = native_authority_snapshot_json(authority)
        transfer = {
            "client_id": owner.client_id,
            "candidate_id": candidate_id,
            "attempt_generation": generation,
            "quota_user_id": subject.user_id,
            "quota_user_pool_id": subject.user_pool_id,
            "physical_authority_id": authority.authority_id,
            "root_generation": authority.root_generation,
            "host_id": authority.host_id,
            "storage_namespace_id": namespace_id,
            "upload_id": upload_id,
            "storage_key": storage_key,
            "quota_reservation_key": candidate_id,
        }
        authority_digest = hashlib.sha256(authority_json.encode("utf-8")).hexdigest()
        transfer_json = execution_json({
            **transfer,
            "version": 1,
            "owner_namespace_id": owner_namespace_id,
            "operation_kind": row["operation_kind"],
            "operation_id": row["operation_id"],
            "request_digest": request_digest,
            "expected_hash": row["expected_hash"],
            "expected_size_bytes": row["expected_size_bytes"],
            "mime_type": row["mime_type"],
            "representation": row["representation"],
            "authority_snapshot_digest": authority_digest,
        })
        transfer_digest = hashlib.sha256(transfer_json.encode("utf-8")).hexdigest()
        return {
            **transfer,
            "transfer_json": transfer_json,
            "transfer_digest": transfer_digest,
            "authority_snapshot_json": authority_json,
            "authority_snapshot_digest": authority_digest,
        }

    def _registered_transfer_row(self, client_id: str, candidate_id: str, generation: int, *, conn: Any) -> Any:
        lock = " FOR UPDATE" if self._db.backend_type == BackendType.POSTGRESQL else ""
        return conn.execute(
            "SELECT * FROM native_chat_transfers WHERE client_id=? AND candidate_id=? AND attempt_generation=?"
            + lock,  # nosec B608 - fixed backend-only lock suffix.
            (client_id, candidate_id, generation),
        ).fetchone()

    @staticmethod
    def _registered_reserve_ack(transfer_digest: str, reservation: NativeQuotaReservation, stamp: str) -> str:
        from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json

        return execution_json({
            "version": 1, "transfer_digest": transfer_digest, **asdict(reservation), "original_quota_json": stamp,
        })

    def _require_registered_reserve_intent(
        self, owner: Any, candidate: Any, transfer: Any, storage: NativeRetentionStorage, *, conn: Any,
        release_state: str | None = None,
    ) -> str | None:
        """Verify the original quota decision and any matching reclamation intent."""
        from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import (
            NativeQuotaConflictError,
            NativeQuotaReservation,
            NativeQuotaReservationStore,
        )

        quota_owner = storage.quota_owner
        identity = self._quota_identity(owner, quota_owner)
        candidate_id, size = candidate["candidate_id"], candidate["expected_size_bytes"]
        intents = conn.execute(
            "SELECT intent_kind,owner_key,size_bytes,state,quota_owner_json FROM native_chat_quota_intents "
            "WHERE client_id=? AND candidate_id=?",
            (owner.client_id, candidate_id),
        ).fetchall()
        ack = transfer["reserve_ack_json"]
        expected_intents = {
            "reserve": (owner.owner_key, size, "pending" if ack is None else "confirmed", identity),
        }
        if release_state is not None:
            expected_intents["release"] = (owner.owner_key, size, release_state, identity)
        if {row["intent_kind"]: tuple(row[field] for field in (
            "owner_key", "size_bytes", "state", "quota_owner_json",
        )) for row in intents} != expected_intents:
            raise ValueError("quota_intent_mismatch")
        if ack is None:
            return None
        try:
            if len(ack) > 4096:
                raise ValueError
            stamp = json.loads(ack)["original_quota_json"]
            NativeQuotaReservationStore.require_registration_stamp(quota_owner, storage.subject, stamp)
        except (TypeError, ValueError, KeyError, RecursionError, NativeQuotaConflictError):
            raise ValueError("quota_intent_mismatch") from None
        expected = NativeQuotaReservation(quota_owner, candidate_id, size, "active")
        if ack != self._registered_reserve_ack(transfer["transfer_digest"], expected, stamp):
            raise ValueError("quota_intent_mismatch")
        return stamp

    def _require_retention_transfer_request(
        self, owner: Any, request: NativeAssetRetentionRequestV1, *, conn: Any,
    ) -> None:
        from .native_storage_schema import require_native_storage_catalog

        self._db.native_forks._require_active_transaction(conn)
        if not isinstance(request, NativeAssetRetentionRequestV1) or request.operation_kind != "native_asset_retention_v1":
            raise ValueError("invalid_retention_request")
        if request.owner_key != owner.owner_key or request.scope != owner.scope:
            raise ValueError("operation_owner_mismatch")
        require_native_storage_catalog(conn, postgres=self._db.backend_type == BackendType.POSTGRESQL, settled=True)

    def _locked_retention_transfer(
        self, owner: Any, operation: dict[str, Any], candidate: Any, storage: NativeRetentionStorage, *, conn: Any,
    ) -> dict[str, Any]:
        """Verify and detach the original transfer with its candidate already locked."""
        binding = self._retention_transfer_binding(
            owner, operation["admission_namespace_id"], candidate, operation["request_digest"], storage,
        )
        candidate_id, generation = candidate["candidate_id"], candidate["attempt_generation"]
        self._require_exclusive_paths(
            owner.client_id, candidate_id, binding["storage_namespace_id"], binding["upload_id"], conn=conn,
        )
        transfer = self._registered_transfer_row(owner.client_id, candidate_id, generation, conn=conn)
        if transfer is None or any(transfer[field] != value for field, value in binding.items()):
            raise ValueError("native_transfer_conflict")
        seal = transfer["physical_registration_json"]
        if seal is not None and self._physical_registration_digest(seal) != transfer["physical_registration_digest"]:
            raise ValueError("native_transfer_conflict")
        return {
            **dict(transfer), "state": candidate["state"], "expected_hash": candidate["expected_hash"],
            "expected_size_bytes": candidate["expected_size_bytes"], "mime_type": candidate["mime_type"],
            "representation": candidate["representation"], "candidate_storage_key": candidate["storage_key"],
        }

    def read_registered_retention_transfer(
        self, owner: Any, request: NativeAssetRetentionRequestV1, generation: int,
        candidate_id: str, storage: NativeRetentionStorage, *, conn: Any, allow_prepared: bool = False,
    ) -> dict[str, Any]:
        """Detach the exact transfer and candidate under the original live attempt."""
        from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json

        self._require_retention_transfer_request(owner, request, conn=conn)
        kind, operation_id, digest = request.operation_kind, request.operation_id, request.request_digest
        self._require_live_attempt(owner, kind, operation_id, digest, generation, datetime.now(timezone.utc), conn=conn)
        operation, candidate = self._locked_candidate_for_operation(owner, kind, operation_id, digest, candidate_id, conn=conn)
        if operation["canonical_request_json"] != execution_json(request.model_dump(mode="json")):
            raise ValueError("operation_id_conflict")
        state = candidate["state"]
        states = ("reserved", "prepared") if allow_prepared else ("reserved",)
        if state not in states or candidate["attempt_generation"] != generation:
            raise ValueError("stale_candidate")
        transfer = self._locked_retention_transfer(owner, operation, candidate, storage, conn=conn)
        if transfer["removal_proof_json"] is not None or transfer["release_ack_json"] is not None:
            raise ValueError("native_transfer_conflict")
        self._require_registered_reserve_intent(owner, candidate, transfer, storage, conn=conn)
        seal = transfer["physical_registration_json"]
        prepared = transfer["prepared_proof_json"]
        candidate_key = candidate["storage_key"]
        if state == "prepared":
            if candidate_key != transfer["storage_key"] or seal is None or transfer["reserve_ack_json"] is None:
                raise ValueError("native_transfer_conflict")
            self._require_registered_prepared_proof(prepared, transfer, storage.authority.root_device)
        elif candidate_key is not None or prepared is not None:
            raise ValueError("native_transfer_conflict")
        self._require_live_attempt(owner, kind, operation_id, digest, generation, datetime.now(timezone.utc), conn=conn)
        return transfer

    def confirm_registered_retention_quota(
        self, owner: Any, request: NativeAssetRetentionRequestV1, generation: int,
        candidate_id: str, storage: NativeRetentionStorage, reservation: NativeQuotaReservation, stamp: str, *, conn: Any,
        allow_prepared: bool = False,
    ) -> dict[str, Any]:
        """Confirm the original ledger response and its intent in the same transaction."""
        from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import (
            NativeQuotaConflictError,
            NativeQuotaReservation,
            NativeQuotaReservationStore,
        )

        transfer = self.read_registered_retention_transfer(
            owner, request, generation, candidate_id, storage, conn=conn, allow_prepared=allow_prepared,
        )
        expected = NativeQuotaReservation(storage.quota_owner, candidate_id, transfer["expected_size_bytes"], "active")
        if not isinstance(reservation, NativeQuotaReservation) or reservation != expected:
            raise ValueError("quota_reservation_unconfirmed")
        try:
            NativeQuotaReservationStore.require_registration_stamp(storage.quota_owner, storage.subject, stamp)
        except NativeQuotaConflictError:
            raise ValueError("quota_intent_mismatch") from None
        ack = self._registered_reserve_ack(transfer["transfer_digest"], reservation, stamp)
        if transfer["reserve_ack_json"] not in (None, ack):
            raise ValueError("quota_intent_mismatch")
        if transfer["reserve_ack_json"] is None:
            stamp = self._db.ctx.utc_now_iso()
            conn.execute(
                "UPDATE native_chat_transfers SET reserve_ack_json=?,updated_at=? "
                "WHERE client_id=? AND candidate_id=? AND attempt_generation=?",
                (ack, stamp, owner.client_id, candidate_id, generation),
            )
            conn.execute(
                "UPDATE native_chat_quota_intents SET state='confirmed',updated_at=? "
                "WHERE client_id=? AND candidate_id=? AND intent_kind='reserve'",
                (stamp, owner.client_id, candidate_id),
            )
            transfer["reserve_ack_json"] = ack
        return transfer

    @staticmethod
    def _physical_registration_digest(proof: str) -> str:
        if not isinstance(proof, str) or not 1 <= len(proof) <= 4096:
            raise ValueError("invalid_native_physical_registration")
        data = proof.encode("utf-8")
        if len(data) > 4096:
            raise ValueError("invalid_native_physical_registration")
        return hashlib.sha256(data).hexdigest()

    def seal_registered_retention_storage(
        self, owner: Any, request: NativeAssetRetentionRequestV1, generation: int,
        candidate_id: str, storage: NativeRetentionStorage, *,
        transfer_digest: str, proof: str, conn: Any,
    ) -> NativeCandidate:
        """Accept only a newly verified proof of the same locked physical transfer."""
        transfer = self.read_registered_retention_transfer(owner, request, generation, candidate_id, storage, conn=conn)
        original = transfer["physical_registration_json"]
        if transfer["transfer_digest"] != transfer_digest or original not in (None, proof):
            raise ValueError("native_transfer_conflict")
        if transfer["reserve_ack_json"] is None:
            raise ValueError("quota_reservation_unconfirmed")
        if transfer["blocker_code"] is not None:
            raise ValueError(transfer["blocker_code"])
        if original is None:
            conn.execute(
                "UPDATE native_chat_transfers SET physical_registration_json=?,physical_registration_digest=?,"
                "updated_at=? WHERE client_id=? AND candidate_id=? AND attempt_generation=?",
                (proof, self._physical_registration_digest(proof), self._db.ctx.utc_now_iso(),
                 owner.client_id, candidate_id, generation),
            )
        return NativeCandidate(candidate_id, generation, "reserved")

    @staticmethod
    def _require_registered_prepared_proof(proof: str | None, transfer: Any, device: int) -> None:
        """Check the exact bounded receipt for a final inode on the original device."""
        from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json

        if not isinstance(proof, str) or not 1 <= len(proof) <= 4096 or not proof.isascii():
            raise ValueError("native_transfer_conflict")
        try:
            inode = json.loads(proof)["inode"]
        except (TypeError, ValueError, KeyError, RecursionError):
            raise ValueError("native_transfer_conflict") from None
        if type(inode) is not int or not 0 < inode < 2**64 or proof != execution_json({
            "version": 1,
            "transfer_digest": transfer["transfer_digest"],
            "physical_registration_digest": transfer["physical_registration_digest"],
            "storage_key": transfer["storage_key"],
            "device": device,
            "inode": inode,
        }):
            raise ValueError("native_transfer_conflict")

    def mark_registered_retention_prepared(
        self, owner: Any, request: NativeAssetRetentionRequestV1, generation: int,
        candidate_id: str, storage: NativeRetentionStorage, *,
        transfer_digest: str, physical_registration_digest: str, proof: str, conn: Any,
    ) -> NativeCandidate:
        """Record final inode evidence while the adapter holds the original physical guard."""
        transfer = self.read_registered_retention_transfer(
            owner, request, generation, candidate_id, storage, conn=conn, allow_prepared=True,
        )
        if transfer["transfer_digest"] != transfer_digest:
            raise ValueError("native_transfer_conflict")
        if transfer["reserve_ack_json"] is None:
            raise ValueError("quota_reservation_unconfirmed")
        if transfer["physical_registration_json"] is None:
            raise ValueError("native_physical_registration_unsealed")
        if transfer["physical_registration_digest"] != physical_registration_digest:
            raise ValueError("native_transfer_conflict")
        if transfer["blocker_code"] is not None:
            raise ValueError(transfer["blocker_code"])
        self._require_registered_prepared_proof(proof, transfer, storage.authority.root_device)
        result = NativeCandidate(candidate_id, generation, "prepared")
        if transfer["state"] == "prepared":
            if transfer["prepared_proof_json"] != proof:
                raise ValueError("native_transfer_conflict")
            return result

        conn.execute("SAVEPOINT native_retention_prepared")
        try:
            stamp = self._db.ctx.utc_now_iso()
            recorded = conn.execute(
                "UPDATE native_chat_transfers SET prepared_proof_json=?,updated_at=? "
                "WHERE client_id=? AND candidate_id=? AND attempt_generation=? AND prepared_proof_json IS NULL",
                (proof, stamp, owner.client_id, candidate_id, generation),
            ).rowcount
            transitioned = conn.execute(
                "UPDATE native_chat_asset_candidates SET state='prepared',storage_key=?,updated_at=? "
                "WHERE client_id=? AND candidate_id=? AND attempt_generation=? AND state='reserved' AND storage_key IS NULL",
                (transfer["storage_key"], stamp, owner.client_id, candidate_id, generation),
            ).rowcount
            if recorded != 1 or transitioned != 1:
                raise ValueError("native_transfer_conflict")
            self._require_live_attempt(
                owner, request.operation_kind, request.operation_id, request.request_digest,
                generation, datetime.now(timezone.utc), conn=conn,
            )
            conn.execute("RELEASE SAVEPOINT native_retention_prepared")
        except BaseException:
            conn.execute("ROLLBACK TO SAVEPOINT native_retention_prepared")
            conn.execute("RELEASE SAVEPOINT native_retention_prepared")
            raise
        return result

    @classmethod
    def _require_registered_removal_proof(cls, proof: str, transfer: dict[str, Any], device: int) -> None:
        """Accept only exact removal evidence for the original sealed candidate."""
        from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json

        if not isinstance(proof, str) or not 1 <= len(proof) <= 4096 or not proof.isascii():
            raise ValueError("native_transfer_conflict")
        try:
            publication = json.loads(proof)["publication_proof"]
            publication_json = execution_json(publication) if publication is not None else None
        except (TypeError, ValueError, KeyError, RecursionError):
            raise ValueError("native_transfer_conflict") from None
        prepared = transfer["prepared_proof_json"]
        if prepared is not None and publication_json != prepared:
            raise ValueError("native_transfer_conflict")
        if publication_json is not None:
            cls._require_registered_prepared_proof(publication_json, transfer, device)
        if proof != execution_json({
            "version": 1,
            "transfer_digest": transfer["transfer_digest"],
            "physical_registration_digest": transfer["physical_registration_digest"],
            "publication_proof": publication,
        }):
            raise ValueError("native_transfer_conflict")

    @staticmethod
    def _registered_release_ack(
        transfer: dict[str, Any], reservation: NativeQuotaReservation, stamp: str,
    ) -> str:
        from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json

        return execution_json({
            "version": 1,
            "transfer_digest": transfer["transfer_digest"],
            "removal_proof_digest": hashlib.sha256(transfer["removal_proof_json"].encode("utf-8")).hexdigest(),
            **asdict(reservation),
            "original_quota_json": stamp,
            "pool_ids": json.loads(stamp)["pool_ids"],
        })

    def _locked_registered_retention_reclamation(
        self, owner: Any, request: NativeAssetRetentionRequestV1, generation: int,
        candidate_id: str, storage: NativeRetentionStorage, *, conn: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Lock the original operation and verify its sealed, unclaimed transfer."""
        from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json
        from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import NativeQuotaReservation

        self._require_retention_transfer_request(owner, request, conn=conn)
        operation, candidate = self._locked_candidate_for_operation(
            owner, request.operation_kind, request.operation_id, request.request_digest, candidate_id, conn=conn,
        )
        if operation["canonical_request_json"] != execution_json(request.model_dump(mode="json")):
            raise ValueError("operation_id_conflict")
        if type(generation) is not int or candidate["attempt_generation"] != generation:
            raise ValueError("stale_reclamation")
        self._require_unclaimed(owner, candidate_id, conn=conn)
        transfer = self._locked_retention_transfer(owner, operation, candidate, storage, conn=conn)
        if transfer["blocker_code"] is not None:
            raise ValueError(transfer["blocker_code"])
        if transfer["physical_registration_json"] is None:
            raise ValueError("native_physical_registration_unsealed")
        state = candidate["state"]
        if state not in ("reserved", "prepared", "reclaiming", "discarded"):
            raise ValueError("candidate_state_conflict")
        operation_generation = operation["attempt_generation"]
        if (
            type(operation_generation) is not int or operation_generation < generation
            or (state != "discarded" and operation_generation != generation)
        ):
            raise ValueError("stale_reclamation")
        prepared = transfer["prepared_proof_json"]
        if (
            (state == "prepared" and prepared is None)
            or (state == "reserved" and prepared is not None)
            or candidate["storage_key"] != (transfer["storage_key"] if prepared is not None else None)
        ):
            raise ValueError("native_transfer_conflict")
        if prepared is not None:
            self._require_registered_prepared_proof(prepared, transfer, storage.authority.root_device)
        removal, release = transfer["removal_proof_json"], transfer["release_ack_json"]
        if (
            (removal is not None and state not in ("reclaiming", "discarded"))
            or (release is not None) != (state == "discarded")
            or (release is not None and removal is None)
        ):
            raise ValueError("native_transfer_conflict")
        release_state = None
        if removal is not None:
            self._require_registered_removal_proof(removal, transfer, storage.authority.root_device)
            release_state = "confirmed" if release is not None else "pending"
        original_stamp = self._require_registered_reserve_intent(
            owner, candidate, transfer, storage, conn=conn, release_state=release_state,
        )
        if original_stamp is None:
            raise ValueError("quota_reservation_unconfirmed")
        if release is not None:
            expected = NativeQuotaReservation(storage.quota_owner, candidate_id, candidate["expected_size_bytes"], "released")
            if release != self._registered_release_ack(transfer, expected, original_stamp):
                raise ValueError("quota_intent_mismatch")
        transfer["original_quota_json"] = original_stamp
        return operation, transfer

    def claim_registered_retention_reclamation(
        self, owner: Any, request: NativeAssetRetentionRequestV1, generation: int,
        candidate_id: str, storage: NativeRetentionStorage, *, now: datetime, conn: Any,
    ) -> dict[str, Any] | None:
        """Fence a sealed candidate after its original lease ends and before physical I/O."""
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("reclamation_now_must_be_aware")
        operation, transfer = self._locked_registered_retention_reclamation(
            owner, request, generation, candidate_id, storage, conn=conn,
        )
        state = transfer["state"]
        if state == "discarded":
            return None
        if state == "reclaiming":
            return transfer
        if operation["state"] == "preparing":
            lease_text = operation["lease_expires_at"]
            if not isinstance(lease_text, str):
                raise ValueError("operation_lease_invalid")
            try:
                expiry = datetime.fromisoformat(lease_text)
            except ValueError as exc:
                raise ValueError("operation_lease_invalid") from exc
            if expiry.tzinfo is None or expiry.utcoffset() is None:
                raise ValueError("operation_lease_invalid")
            if expiry > now:
                return None
        changed = conn.execute(
            "UPDATE native_chat_asset_candidates SET state='reclaiming',updated_at=? "
            "WHERE client_id=? AND candidate_id=? AND attempt_generation=? AND state=?",
            (self._db.ctx.utc_now_iso(), owner.client_id, candidate_id, generation, state),
        ).rowcount
        if changed != 1:
            raise ValueError("stale_reclamation")
        return {**transfer, "state": "reclaiming"}

    def read_registered_retention_reclamation(
        self, owner: Any, request: NativeAssetRetentionRequestV1, generation: int,
        candidate_id: str, storage: NativeRetentionStorage, *, conn: Any,
    ) -> dict[str, Any]:
        """Read only the fenced candidate or its fully acknowledged final state."""
        _, transfer = self._locked_registered_retention_reclamation(
            owner, request, generation, candidate_id, storage, conn=conn,
        )
        if transfer["state"] not in ("reclaiming", "discarded"):
            raise ValueError("candidate_not_reclaiming")
        return transfer

    def record_registered_retention_removal(
        self, owner: Any, request: NativeAssetRetentionRequestV1, generation: int,
        candidate_id: str, storage: NativeRetentionStorage, *, proof: str, conn: Any,
    ) -> dict[str, Any]:
        """Record guarded physical removal and an independent quota release intent atomically."""
        transfer = self.read_registered_retention_reclamation(owner, request, generation, candidate_id, storage, conn=conn)
        self._require_registered_removal_proof(proof, transfer, storage.authority.root_device)
        if transfer["removal_proof_json"] == proof:
            return transfer
        if transfer["removal_proof_json"] is not None:
            raise ValueError("native_transfer_conflict")
        key = (owner.client_id, candidate_id, generation)
        stamp = self._db.ctx.utc_now_iso()
        conn.execute("SAVEPOINT native_retention_removal")
        try:
            recorded = conn.execute(
                "UPDATE native_chat_transfers SET removal_proof_json=?,updated_at=? "
                "WHERE client_id=? AND candidate_id=? AND attempt_generation=? AND removal_proof_json IS NULL",
                (proof, stamp, *key),
            ).rowcount
            inserted = conn.execute(
                "INSERT INTO native_chat_quota_intents "
                "(client_id,candidate_id,intent_kind,owner_key,size_bytes,state,created_at,updated_at,quota_owner_json) "
                "VALUES (?,?,'release',?,?,'pending',?,?,?)",
                (owner.client_id, candidate_id, owner.owner_key, transfer["expected_size_bytes"], stamp, stamp,
                 self._quota_identity(owner, storage.quota_owner)),
            ).rowcount
            if recorded != 1 or inserted != 1:
                raise ValueError("native_transfer_conflict")
        except BaseException:
            conn.execute("ROLLBACK TO SAVEPOINT native_retention_removal")
            raise
        finally:
            conn.execute("RELEASE SAVEPOINT native_retention_removal")
        return {**transfer, "removal_proof_json": proof, "updated_at": stamp}

    def finish_registered_retention_reclamation(
        self, owner: Any, request: NativeAssetRetentionRequestV1, generation: int,
        candidate_id: str, storage: NativeRetentionStorage, *, reservation: NativeQuotaReservation,
        stamp: str, conn: Any,
    ) -> bool:
        """Discard only after recording the original authority's exact released allocation."""
        from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import NativeQuotaReservation

        transfer = self.read_registered_retention_reclamation(owner, request, generation, candidate_id, storage, conn=conn)
        expected = NativeQuotaReservation(storage.quota_owner, candidate_id, transfer["expected_size_bytes"], "released")
        if (
            transfer["removal_proof_json"] is None
            or not isinstance(reservation, NativeQuotaReservation) or reservation != expected
            or stamp != transfer["original_quota_json"]
        ):
            raise NativeQuotaReleasePendingError("quota_release_unconfirmed")
        if transfer["state"] == "discarded":
            return False
        ack = self._registered_release_ack(transfer, reservation, stamp)
        key = (owner.client_id, candidate_id, generation)
        now = self._db.ctx.utc_now_iso()
        conn.execute("SAVEPOINT native_retention_release")
        try:
            recorded = conn.execute(
                "UPDATE native_chat_transfers SET release_ack_json=?,updated_at=? "
                "WHERE client_id=? AND candidate_id=? AND attempt_generation=? AND release_ack_json IS NULL",
                (ack, now, *key),
            ).rowcount
            confirmed = conn.execute(
                "UPDATE native_chat_quota_intents SET state='confirmed',updated_at=? "
                "WHERE client_id=? AND candidate_id=? AND intent_kind='release' AND state='pending'",
                (now, owner.client_id, candidate_id),
            ).rowcount
            transitioned = conn.execute(
                "UPDATE native_chat_asset_candidates SET state='discarded',updated_at=? "
                "WHERE client_id=? AND candidate_id=? AND attempt_generation=? AND state='reclaiming'",
                (now, *key),
            ).rowcount
            if recorded != 1 or confirmed != 1 or transitioned != 1:
                raise ValueError("native_transfer_conflict")
        except BaseException:
            conn.execute("ROLLBACK TO SAVEPOINT native_retention_release")
            raise
        finally:
            conn.execute("RELEASE SAVEPOINT native_retention_release")
        return True

    def block_registered_retention_storage(
        self, client_id: str, candidate_id: str, generation: int, transfer_digest: str, code: str, *,
        observed_physical_digest: str | None, conn: Any,
    ) -> None:
        """Retain a physical refusal on precisely the original candidate transfer."""
        self._db.native_forks._require_active_transaction(conn)
        if client_id != self._db.client_id:
            raise ValueError("operation_owner_mismatch")
        conn.execute(
            "UPDATE native_chat_transfers SET blocker_code=?,updated_at=? "
            "WHERE client_id=? AND candidate_id=? AND attempt_generation=? AND transfer_digest=? "
            "AND COALESCE(physical_registration_digest,'')=?",
            (code, self._db.ctx.utc_now_iso(), client_id, candidate_id, generation,
             transfer_digest, observed_physical_digest or ""),
        )

    @staticmethod
    def require_unregistered_candidate(client_id: str, candidate_id: str, *, conn: Any) -> None:
        """Keep legacy writers and reclamation away from registered transfer evidence."""
        if conn.execute(
            "SELECT 1 FROM native_chat_transfers WHERE client_id=? AND candidate_id=?",
            (client_id, candidate_id),
        ).fetchone() is not None:
            raise ValueError("native_physical_registration_unsealed")

    def _require_exclusive_paths(
        self,
        client_id: str,
        candidate_id: str,
        namespace_id: str,
        upload_id: str,
        *,
        conn: Any,
    ) -> None:
        """Retain path ownership even after discard so old workers cannot alias new bytes."""
        other = conn.execute(
            "SELECT 1 FROM native_chat_asset_candidates WHERE client_id = ? AND candidate_id <> ? "
            "AND (storage_namespace_id = ? OR upload_id = ?) LIMIT 1",
            (client_id, candidate_id, namespace_id, upload_id),
        ).fetchone()
        if other is not None:
            raise ValueError("candidate_storage_identity_conflict")

    def read_candidate_for_write(
        self,
        owner: Any,
        kind: str,
        operation_id: str,
        request_digest: str,
        generation: int,
        candidate_id: str,
        *,
        now: datetime,
        conn: Any,
    ) -> dict[str, Any]:
        """Detach one reserved descriptor after the guarded writer's short admission."""
        self._require_live_attempt(owner, kind, operation_id, request_digest, generation, now, conn=conn)
        row = self._candidate_row(owner.client_id, candidate_id, conn=conn)
        if row is None or any(
            (
                row["owner_key"] != owner.owner_key,
                row["operation_kind"] != kind,
                row["operation_id"] != operation_id,
                row["attempt_generation"] != generation,
            )
        ):
            raise ValueError("candidate_not_found")
        if row["state"] != "reserved":
            raise ValueError("candidate_state_conflict")
        self._require_exclusive_paths(
            owner.client_id, candidate_id, row["storage_namespace_id"], row["upload_id"], conn=conn
        )
        self._require_confirmed_quota(owner, row, conn=conn)
        self._require_live_attempt(
            owner, kind, operation_id, request_digest, generation, datetime.now(timezone.utc), conn=conn
        )
        return dict(row)

    def _require_confirmed_quota(self, owner: Any, row: Any, *, conn: Any) -> None:
        """Require the original confirmed reservation before writes or adoption."""
        candidate_id = row["candidate_id"]
        self.require_unregistered_candidate(owner.client_id, candidate_id, conn=conn)
        quota = conn.execute(
            "SELECT owner_key,size_bytes,state FROM native_chat_quota_intents "
            "WHERE client_id = ? AND candidate_id = ? AND intent_kind = 'reserve'",
            (owner.client_id, candidate_id),
        ).fetchone()
        if quota is None or quota["state"] != "confirmed":
            raise ValueError("quota_reservation_unconfirmed")
        if quota["owner_key"] != owner.owner_key or quota["size_bytes"] != row["expected_size_bytes"]:
            raise ValueError("quota_intent_mismatch")
        if (
            conn.execute(
                "SELECT 1 FROM native_chat_quota_intents WHERE client_id = ? AND candidate_id = ? AND intent_kind = 'release'",
                (owner.client_id, candidate_id),
            ).fetchone()
            is not None
        ):
            raise ValueError("candidate_release_started")

    @staticmethod
    def _quota_identity(owner: Any, quota_owner: Any) -> str:
        """Freeze authenticated account, native scope and applicable pool attribution."""
        import json
        from dataclasses import asdict

        from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import NativeQuotaOwner
        if (not isinstance(quota_owner, NativeQuotaOwner)
                or str(quota_owner.user_id) != owner.client_id
                or quota_owner.owner_key != owner.owner_key
                or quota_owner.scope_type != owner.scope.kind
                or quota_owner.workspace_id != owner.scope.workspace_id):
            raise ValueError('quota_intent_mismatch')
        return json.dumps(asdict(quota_owner), sort_keys=True, separators=(',', ':'))

    def record_quota_reservation_intent(
        self, owner: Any, kind: str, operation_id: str, request_digest: str,
        candidate_id: str, generation: int, quota_owner: Any, *, conn: Any,
    ) -> tuple[int, NativeAdmission]:
        """Commit the intent and detach its original admission before external allocation."""
        identity = self._quota_identity(owner, quota_owner)
        self._require_live_attempt(owner, kind, operation_id, request_digest, generation, datetime.now(timezone.utc), conn=conn)
        operation, candidate = self._locked_candidate_for_operation(owner, kind, operation_id, request_digest, candidate_id, conn=conn)
        self.require_unregistered_candidate(owner.client_id, candidate_id, conn=conn)
        if candidate['attempt_generation'] != generation or candidate['state'] != 'reserved':
            raise ValueError('stale_candidate')
        if conn.execute("SELECT 1 FROM native_chat_quota_intents WHERE client_id = ? AND candidate_id = ? AND intent_kind = 'release'", (owner.client_id, candidate_id)).fetchone():
            raise ValueError('candidate_release_started')
        stamp = self._db.ctx.utc_now_iso()
        conn.execute(
            "INSERT INTO native_chat_quota_intents (client_id,candidate_id,intent_kind,owner_key,size_bytes,state,created_at,updated_at,quota_owner_json) "
            "VALUES (?,?,'reserve',?,?,'pending',?,?,?) ON CONFLICT (client_id,candidate_id,intent_kind) DO NOTHING",
            (owner.client_id, candidate_id, owner.owner_key, candidate['expected_size_bytes'], stamp, stamp, identity),
        )
        row = conn.execute("SELECT owner_key,size_bytes,quota_owner_json FROM native_chat_quota_intents WHERE client_id = ? AND candidate_id = ? AND intent_kind = 'reserve'", (owner.client_id, candidate_id)).fetchone()
        if (row is None or row['owner_key'] != owner.owner_key or row['size_bytes'] != candidate['expected_size_bytes']
                or row['quota_owner_json'] != identity):
            raise ValueError('quota_intent_mismatch')
        self._require_live_attempt(owner, kind, operation_id, request_digest, generation, datetime.now(timezone.utc), conn=conn)
        return candidate['expected_size_bytes'], NativeAdmission(
            owner.client_id, operation["admission_epoch"], operation["admission_namespace_id"],
        )

    def reconcile_prepared_quota(
        self,
        owner: Any,
        kind: str,
        operation_id: str,
        request_digest: str,
        candidate_id: str,
        generation: int,
        quota_owner: Any,
        reservation: Any,
        *,
        conn: Any,
    ) -> bool:
        """Accept prepared replay only under its original confirmed active authority."""
        from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import NativeQuotaReservation

        self._db.native_forks._require_active_transaction(conn)
        identity = self._quota_identity(owner, quota_owner)
        self._require_live_attempt(
            owner, kind, operation_id, request_digest, generation, datetime.now(timezone.utc), conn=conn
        )
        _, candidate = self._locked_candidate_for_operation(
            owner, kind, operation_id, request_digest, candidate_id, conn=conn
        )
        if candidate["state"] != "prepared":
            return False
        if candidate["attempt_generation"] != generation:
            raise ValueError("stale_candidate")
        self._require_confirmed_quota(owner, candidate, conn=conn)
        intent = conn.execute(
            "SELECT quota_owner_json FROM native_chat_quota_intents "
            "WHERE client_id = ? AND candidate_id = ? AND intent_kind = 'reserve'",
            (owner.client_id, candidate_id),
        ).fetchone()
        if intent is None or intent["quota_owner_json"] != identity:
            raise ValueError("quota_intent_mismatch")
        if (
            not isinstance(reservation, NativeQuotaReservation)
            or reservation.candidate_key != candidate_id
            or reservation.owner != quota_owner
            or reservation.size_bytes != candidate["expected_size_bytes"]
            or reservation.state != "active"
        ):
            raise ValueError("quota_reservation_unconfirmed")
        self._require_live_attempt(
            owner, kind, operation_id, request_digest, generation, datetime.now(timezone.utc), conn=conn
        )
        return True

    def confirm_quota_reservation(
        self, owner: Any, kind: str, operation_id: str, request_digest: str,
        candidate_id: str, generation: int, quota_owner: Any, reservation: Any, *, conn: Any,
    ) -> None:
        """Recheck the original live writer after the external response before allowing bytes."""
        size, _admission = self.record_quota_reservation_intent(owner, kind, operation_id, request_digest, candidate_id, generation, quota_owner, conn=conn)
        if reservation is None or reservation.candidate_key != candidate_id or reservation.owner != quota_owner or reservation.size_bytes != size or reservation.state != 'active':
            raise ValueError('quota_reservation_unconfirmed')
        conn.execute("UPDATE native_chat_quota_intents SET state = 'confirmed', updated_at = ? WHERE client_id = ? AND candidate_id = ? AND intent_kind = 'reserve'", (self._db.ctx.utc_now_iso(), owner.client_id, candidate_id))

    def read_quota_release_intent(
        self, owner: Any, kind: str, operation_id: str, request_digest: str, candidate_id: str, *, conn: Any,
    ) -> tuple[Any, int, int]:
        """Read only the immutable release identity produced by guarded byte removal."""
        import json

        from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import NativeQuotaOwner
        _, candidate = self._locked_candidate_for_operation(owner, kind, operation_id, request_digest, candidate_id, conn=conn)
        self.require_unregistered_candidate(owner.client_id, candidate_id, conn=conn)
        if candidate['state'] not in {'reclaiming', 'discarded'}:
            raise ValueError('candidate_not_reclaiming')
        self._require_unclaimed(owner, candidate_id, conn=conn)
        row = conn.execute("SELECT owner_key,size_bytes,quota_owner_json FROM native_chat_quota_intents WHERE client_id = ? AND candidate_id = ? AND intent_kind = 'release'", (owner.client_id, candidate_id)).fetchone()
        if row is None or row['owner_key'] != owner.owner_key or row['size_bytes'] != candidate['expected_size_bytes'] or row['quota_owner_json'] is None:
            raise ValueError('quota_intent_mismatch')
        quota_owner = NativeQuotaOwner(**json.loads(row['quota_owner_json']))
        if self._quota_identity(owner, quota_owner) != row['quota_owner_json']:
            raise ValueError('quota_intent_mismatch')
        return quota_owner, row['size_bytes'], candidate['attempt_generation']

    def confirm_quota_release(
        self, owner: Any, kind: str, operation_id: str, request_digest: str, candidate_id: str,
        reservation: Any, *, conn: Any,
    ) -> int:
        """Confirm original released authority, keeping unknown outcomes pending."""
        quota_owner, size, generation = self.read_quota_release_intent(owner, kind, operation_id, request_digest, candidate_id, conn=conn)
        if reservation is None or reservation.candidate_key != candidate_id or reservation.owner != quota_owner or reservation.size_bytes != size or reservation.state != 'released':
            raise NativeQuotaReleasePendingError('quota_release_unconfirmed')
        conn.execute("UPDATE native_chat_quota_intents SET state = 'confirmed', updated_at = ? WHERE client_id = ? AND candidate_id = ? AND intent_kind = 'release'", (self._db.ctx.utc_now_iso(), owner.client_id, candidate_id))
        return generation

    def record_release_after_removal(
        self,
        owner: Any,
        kind: str,
        operation_id: str,
        request_digest: str,
        candidate_id: str,
        generation: int,
        *,
        conn: Any,
    ) -> None:
        """Record a pending authority reconciliation only after guarded physical removal."""
        _, row = self._locked_candidate_for_operation(
            owner, kind, operation_id, request_digest, candidate_id, conn=conn
        )
        self.require_unregistered_candidate(owner.client_id, candidate_id, conn=conn)
        if row["attempt_generation"] != generation or row["state"] != "reclaiming":
            raise ValueError("stale_reclamation")
        self._require_unclaimed(owner, candidate_id, conn=conn)
        reserve = conn.execute(
            "SELECT owner_key,size_bytes,quota_owner_json FROM native_chat_quota_intents "
            "WHERE client_id = ? AND candidate_id = ? AND intent_kind = 'reserve'",
            (owner.client_id, candidate_id),
        ).fetchone()
        if reserve is None:
            return
        if reserve["owner_key"] != owner.owner_key or reserve["size_bytes"] != row["expected_size_bytes"]:
            raise ValueError("quota_intent_mismatch")
        stamp = self._db.ctx.utc_now_iso()
        conn.execute(
            "INSERT INTO native_chat_quota_intents "
            "(client_id,candidate_id,intent_kind,owner_key,size_bytes,state,created_at,updated_at,quota_owner_json) "
            "VALUES (?,?,'release',?,?,'pending',?,?,?) ON CONFLICT (client_id,candidate_id,intent_kind) DO NOTHING",
            (owner.client_id, candidate_id, owner.owner_key, row["expected_size_bytes"], stamp, stamp, reserve['quota_owner_json']),
        )
        release = conn.execute(
            "SELECT owner_key,size_bytes,quota_owner_json FROM native_chat_quota_intents "
            "WHERE client_id = ? AND candidate_id = ? AND intent_kind = 'release'",
            (owner.client_id, candidate_id),
        ).fetchone()
        if (
            release is None
            or release["owner_key"] != owner.owner_key
            or release["size_bytes"] != row["expected_size_bytes"]
            or release['quota_owner_json'] != reserve['quota_owner_json']
        ):
            raise ValueError("quota_intent_mismatch")

    def mark_candidate_prepared(
        self, owner: Any, kind: str, operation_id: str, request_digest: str,
        generation: int, candidate_id: str, actual_hash: str, actual_size: int,
        actual_mime: str, storage_key: str, *, now: datetime, conn: Any,
    ) -> NativeCandidate:
        """Record a caller-verified descriptor only for a live exact candidate."""
        if not isinstance(storage_key, str) or not 1 <= len(storage_key) <= 1024:
            raise ValueError("invalid_storage_key")
        now = self._require_live_attempt(owner, kind, operation_id, request_digest, generation, now, conn=conn)
        row = self._candidate_row(owner.client_id, candidate_id, conn=conn)
        if row is None or any((row["owner_key"] != owner.owner_key,
                               row["operation_kind"] != kind,
                               row["operation_id"] != operation_id,
                               row["attempt_generation"] != generation)):
            raise ValueError("candidate_not_found")
        self.require_unregistered_candidate(owner.client_id, candidate_id, conn=conn)
        if (row["expected_hash"] != actual_hash or row["expected_size_bytes"] != actual_size
                or row["mime_type"] != actual_mime):
            raise ValueError("candidate_content_mismatch")
        if row["state"] == "prepared":
            if row["storage_key"] != storage_key:
                raise ValueError("candidate_id_conflict")
            return NativeCandidate(candidate_id, generation, "prepared")
        if row["state"] != "reserved":
            raise ValueError("candidate_state_conflict")
        conn.execute(
            "UPDATE native_chat_asset_candidates SET state = 'prepared', storage_key = ?, updated_at = ? "
            "WHERE client_id = ? AND candidate_id = ? AND state = 'reserved'",
            (storage_key, now.isoformat(), owner.client_id, candidate_id),
        )
        return NativeCandidate(candidate_id, generation, "prepared")

    def adopt_fork_candidate(
        self, owner: Any, operation_id: str, request_digest: str, generation: int,
        candidate_id: str, conversation_id: str, *, now: datetime, conn: Any,
    ) -> dict[str, Any]:
        """Install one exact live child claim in the caller's native fork transaction.

        Graph/reference/receipt failures must roll back this same transaction.
        This private transition performs no byte or external quota work and grants no readiness.
        """
        self._db.native_forks._require_active_transaction(conn)
        if not isinstance(conversation_id, str) or not 1 <= len(conversation_id) <= 256:
            raise ValueError("invalid_native_child_identity")
        kind = "native_fork_v1"
        now = self._require_live_attempt(owner, kind, operation_id, request_digest, generation, now, conn=conn)
        lock = " FOR UPDATE" if self._db.backend_type == BackendType.POSTGRESQL else ""
        child = conn.execute(
            "SELECT client_id,scope_type,workspace_id,deleted,"
            "required_projection_version,native_creation_operation_kind,native_creation_operation_id "
            "FROM conversations WHERE id = ? AND client_id = ?" + lock,  # nosec B608 - fixed backend-only lock suffix.
            (conversation_id, owner.client_id),
        ).fetchone()
        if child is None or any((
            child["scope_type"] != owner.scope.kind, child["workspace_id"] != owner.scope.workspace_id,
            bool(child["deleted"]),
            child["required_projection_version"] != "native-fork-v1",
            child["native_creation_operation_kind"] != kind,
            child["native_creation_operation_id"] != operation_id,
        )):
            raise ValueError("native_child_adoption_conflict")
        row = self._candidate_row(owner.client_id, candidate_id, conn=conn)
        if row is None or any((
            row["owner_key"] != owner.owner_key, row["operation_kind"] != kind,
            row["operation_id"] != operation_id, row["attempt_generation"] != generation,
        )):
            raise ValueError("candidate_not_found")
        if row["state"] not in {"prepared", "adopted"}:
            raise ValueError("candidate_state_conflict")
        if row["representation"] not in {
            "embedded_image_v1", "generated_image_revision_v1", "document_original_v1", "document_text_v1",
        } or row["expected_size_bytes"] < 1:
            raise ValueError("native_asset_representation_unsupported")
        canonical_key = namespace_storage_key(row["storage_namespace_id"], "sha256:" + row["expected_hash"])
        if row["storage_key"] != canonical_key:
            raise ValueError("candidate_storage_identity_conflict")
        self._require_exclusive_paths(owner.client_id, candidate_id, row["storage_namespace_id"], row["upload_id"], conn=conn)
        self._require_confirmed_quota(owner, row, conn=conn)
        claims = conn.execute(
            "SELECT * FROM native_chat_asset_claims WHERE client_id = ? AND candidate_id = ? "
            "ORDER BY claim_id" + lock,  # nosec B608 - fixed backend-only lock suffix.
            (owner.client_id, candidate_id),
        ).fetchall()
        expected = {
            "client_id": owner.client_id, "owner_key": owner.owner_key, "conversation_id": conversation_id,
            "candidate_id": candidate_id, "asset_revision": 1, "content_hash": row["expected_hash"],
            "size_bytes": row["expected_size_bytes"], "mime_type": row["mime_type"],
            "representation": row["representation"], "state": "live",
        }
        self._require_live_attempt(owner, kind, operation_id, request_digest, generation, datetime.now(timezone.utc), conn=conn)
        if row["state"] == "adopted":
            if len(claims) != 1 or any(claims[0][key] != value for key, value in expected.items()):
                raise ValueError("candidate_claim_conflict")
            return dict(claims[0])
        if claims:
            raise ValueError("candidate_claim_conflict")
        claim_id, asset_id = self._db.ctx.new_uuid(), self._db.ctx.new_uuid()
        stamp = now.isoformat()
        conn.execute(
            "INSERT INTO native_chat_asset_claims "
            "(client_id,claim_id,owner_key,conversation_id,candidate_id,asset_id,asset_revision,"
            "content_hash,size_bytes,mime_type,representation,state,created_at,updated_at) "
            "VALUES (?,?,?,?,?,?,1,?,?,?,?, 'live',?,?)",
            (owner.client_id, claim_id, owner.owner_key, conversation_id, candidate_id, asset_id,
             row["expected_hash"], row["expected_size_bytes"], row["mime_type"], row["representation"], stamp, stamp),
        )
        changed = conn.execute(
            "UPDATE native_chat_asset_candidates SET state = 'adopted',updated_at = ? "
            "WHERE client_id = ? AND candidate_id = ? AND state = 'prepared' AND attempt_generation = ?",
            (stamp, owner.client_id, candidate_id, generation),
        )
        if changed.rowcount != 1:
            raise ValueError("candidate_state_conflict")
        return dict(conn.execute(
            "SELECT * FROM native_chat_asset_claims WHERE client_id = ? AND claim_id = ?",
            (owner.client_id, claim_id),
        ).fetchone())

    def read_committed_asset(
        self, owner: Any, conversation_id: str, asset_id: str, revision: str, *, conn: Any,
    ) -> dict[str, Any]:
        """Detach exact committed/restored fork bytes; this grants no bundle readiness."""
        self._db.native_forks._require_active_transaction(conn)
        if owner.client_id != self._db.client_id:
            raise ValueError("operation_owner_mismatch")
        if any(not isinstance(value, str) or not 1 <= len(value) <= bound
               for value, bound in ((conversation_id, 256), (asset_id, 256), (revision, 128))):
            raise ValueError("invalid_native_asset_identity")
        matches = conn.execute(
            "SELECT a.claim_id,a.candidate_id,a.asset_revision,c.operation_kind,c.operation_id "
            "FROM native_chat_asset_claims a JOIN native_chat_asset_candidates c "
            "ON c.client_id = a.client_id AND c.candidate_id = a.candidate_id "
            "WHERE a.client_id = ? AND a.owner_key = ? AND a.conversation_id = ? AND a.asset_id = ? "
            "AND a.asset_revision = ?",
            (owner.client_id, owner.owner_key, conversation_id, asset_id, revision),
        ).fetchall()
        if len(matches) != 1 or str(matches[0]["asset_revision"]) != revision:
            raise ValueError("native_asset_not_found")
        initial = matches[0]
        if initial["operation_kind"] != "native_fork_v1":
            raise ValueError("native_asset_read_unsupported")
        operation = self._db.native_forks._row(owner, "native_fork_v1", initial["operation_id"], conn=conn)
        if operation is None:
            raise ValueError("operation_not_recorded")
        self._db.native_forks._check_identity(operation, owner, operation["request_digest"])
        if (
            not (
                operation["state"] == "committed"
                or (operation["state"] == "gone" and operation["terminal_reason"] == "child_deleted")
            )
            or operation["child_conversation_id"] != conversation_id
        ):
            raise ValueError("native_asset_operation_uncommitted")
        self._db.native_forks.lock_open_workspace(owner, conn=conn)
        lock = " FOR UPDATE" if self._db.backend_type == BackendType.POSTGRESQL else ""
        child = conn.execute(
            "SELECT scope_type,workspace_id,deleted,required_projection_version,"
            "native_creation_operation_kind,native_creation_operation_id "
            "FROM conversations WHERE client_id = ? AND id = ?" + lock,  # nosec B608 - fixed backend-only lock suffix.
            (owner.client_id, conversation_id),
        ).fetchone()
        if child is None or any((
            child["scope_type"] != owner.scope.kind, child["workspace_id"] != owner.scope.workspace_id,
            bool(child["deleted"]), child["required_projection_version"] != "native-fork-v1",
            operation["projection_version"] != child["required_projection_version"],
            child["native_creation_operation_kind"] != "native_fork_v1",
            child["native_creation_operation_id"] != initial["operation_id"],
        )):
            raise ValueError("native_asset_conversation_unavailable")
        candidate = self._candidate_row(owner.client_id, initial["candidate_id"], conn=conn)
        claim = conn.execute(
            "SELECT * FROM native_chat_asset_claims WHERE client_id = ? AND claim_id = ?" + lock,  # nosec B608 - fixed backend-only lock suffix.
            (owner.client_id, initial["claim_id"]),
        ).fetchone()
        return self._committed_claim_descriptor(
            owner, conversation_id, asset_id, revision, operation, candidate, claim, conn=conn,
        )

    def _committed_claim_descriptor(
        self,
        owner: Any,
        conversation_id: str,
        asset_id: str,
        revision: str,
        operation: Any,
        candidate: Any,
        claim: Any,
        *,
        conn: Any,
    ) -> dict[str, Any]:
        """Validate already-read provenance without acquiring an operation lock."""
        if (
            candidate is None
            or claim is None
            or any(
                (
                    candidate["state"] != "adopted",
                    candidate["owner_key"] != owner.owner_key,
                    candidate["attempt_generation"] != operation["attempt_generation"],
                    candidate["operation_kind"] != "native_fork_v1",
                    candidate["operation_id"] != operation["operation_id"],
                    claim["state"] != "live",
                    claim["owner_key"] != owner.owner_key,
                    claim["conversation_id"] != conversation_id,
                    claim["asset_id"] != asset_id,
                    str(claim["asset_revision"]) != revision,
                    claim["candidate_id"] != candidate["candidate_id"],
                    claim["content_hash"] != candidate["expected_hash"],
                    claim["size_bytes"] != candidate["expected_size_bytes"],
                    claim["mime_type"] != candidate["mime_type"],
                    claim["representation"] != candidate["representation"],
                    claim["size_bytes"] < 1,
                    claim["representation"]
                    not in {
                        "embedded_image_v1",
                        "generated_image_revision_v1",
                        "document_original_v1",
                        "document_text_v1",
                    },
                )
            )
        ):
            raise ValueError("native_asset_claim_conflict")
        self._require_confirmed_quota(owner, candidate, conn=conn)
        self._require_exclusive_paths(
            owner.client_id, candidate["candidate_id"], candidate["storage_namespace_id"], candidate["upload_id"], conn=conn
        )
        key = namespace_storage_key(
            candidate["storage_namespace_id"], "sha256:" + candidate["expected_hash"]
        )
        if candidate["storage_key"] != key:
            raise ValueError("candidate_storage_identity_conflict")
        return {
            **{
                field: claim[field]
                for field in (
                    "claim_id",
                    "client_id",
                    "owner_key",
                    "conversation_id",
                    "candidate_id",
                    "asset_id",
                    "asset_revision",
                    "content_hash",
                    "size_bytes",
                    "mime_type",
                    "representation",
                )
            },
            **{
                field: candidate[field]
                for field in ("storage_namespace_id", "upload_id", "storage_key", "attempt_generation")
            },
        }


    def read_native_asset_context(self, owner: Any, conversation_id: str, *, conn: Any) -> NativeAssetContextV1:
        """Read private fork-backed context metadata; never read bytes or publish readiness."""
        self._db.native_forks._require_active_transaction(conn)
        if owner.client_id != self._db.client_id:
            raise ValueError("operation_owner_mismatch")
        if not isinstance(conversation_id, str) or not 1 <= len(conversation_id) <= 256:
            raise ValueError("invalid_native_asset_identity")
        self._db.native_forks.lock_open_workspace(owner, conn=conn)
        lock = " FOR UPDATE" if self._db.backend_type == BackendType.POSTGRESQL else ""
        child = conn.execute(
            "SELECT scope_type,workspace_id,deleted,required_projection_version,"
            "native_creation_operation_kind,native_creation_operation_id,native_bundle_json "
            "FROM conversations WHERE client_id = ? AND id = ?" + lock,  # nosec B608 - fixed backend-only lock suffix.
            (owner.client_id, conversation_id),
        ).fetchone()
        if child is None or any(
            (
                child["scope_type"] != owner.scope.kind,
                child["workspace_id"] != owner.scope.workspace_id,
                bool(child["deleted"]),
                child["required_projection_version"] != "native-fork-v1",
                child["native_creation_operation_kind"] != "native_fork_v1",
            )
        ):
            raise ValueError("native_asset_context_unsupported")
        try:
            bundle = json.loads(child["native_bundle_json"])
            if (
                not isinstance(bundle, dict)
                or type(bundle.get("version")) is not int
                or bundle["version"] != 1
                or bundle.get("state") != "ready"
                or bundle.get("required_projection_version") != "native-fork-v1"
                or type(bundle.get("settings_revision")) is not int
                or bundle["settings_revision"] < 1
            ):
                raise ValueError("invalid_native_bundle")
            context = NativeAssetContextV1(asset_manifest_revision=bundle["asset_manifest_revision"], asset_manifest=())
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError("native_asset_context_invalid") from exc
        # Deletion/publication waits on this conversation; no operation lock is taken in reverse order.
        operation = conn.execute(
            "SELECT * FROM native_chat_operations WHERE client_id = ? AND operation_kind = 'native_fork_v1' "
            "AND operation_id = ?",
            (owner.client_id, child["native_creation_operation_id"]),
        ).fetchone()
        if operation is None:
            raise ValueError("native_asset_operation_uncommitted")
        self._db.native_forks._check_identity(operation, owner, operation["request_digest"])
        if (
            operation["state"] not in {"committed", "gone"}
            or operation["child_conversation_id"] != conversation_id
            or operation["projection_version"] != child["required_projection_version"]
        ):
            raise ValueError("native_asset_operation_uncommitted")
        references = conn.execute(
            "SELECT * FROM native_chat_asset_references WHERE client_id = ? AND conversation_id = ? "
            "ORDER BY position,reference_id" + lock,  # nosec B608 - fixed backend-only lock suffix.
            (owner.client_id, conversation_id),
        ).fetchall()
        positions = set()
        for reference in references:
            if (
                reference["owner_key"] != owner.owner_key
                or reference["role"] is None
                or type(reference["position"]) is not int
                or reference["position"] < 0
                or reference["position"] in positions
                or type(reference["revision"]) is not int
                or reference["revision"] < 1
                or reference["context_enabled"] not in (False, True, 0, 1)
            ):
                raise ValueError("native_asset_reference_invalid")
            positions.add(reference["position"])
        # Lock candidates before claims in deterministic order, matching existing reclamation.
        initial_claims = conn.execute(
            "SELECT * FROM native_chat_asset_claims WHERE client_id = ? AND conversation_id = ?",
            (owner.client_id, conversation_id),
        ).fetchall()
        initial_by_id = {claim["claim_id"]: claim for claim in initial_claims}
        if any(reference["claim_id"] not in initial_by_id for reference in references):
            raise ValueError("native_asset_claim_conflict")
        candidate_ids = {initial_by_id[reference["claim_id"]]["candidate_id"] for reference in references}
        if None in candidate_ids:
            raise ValueError("native_asset_claim_conflict")
        candidates = {
            candidate_id: self._candidate_row(owner.client_id, candidate_id, conn=conn)
            for candidate_id in sorted(candidate_ids)
        }
        claims = conn.execute(
            "SELECT * FROM native_chat_asset_claims WHERE client_id = ? AND conversation_id = ? "
            "ORDER BY claim_id" + lock,  # nosec B608 - fixed backend-only lock suffix.
            (owner.client_id, conversation_id),
        ).fetchall()
        by_id = {claim["claim_id"]: claim for claim in claims}
        identities = Counter((claim["asset_id"], claim["asset_revision"]) for claim in claims)
        entries = []
        for reference in references:
            claim = by_id.get(reference["claim_id"])
            if claim is None or claim["candidate_id"] not in candidates:
                raise ValueError("native_asset_claim_conflict")
            if type(claim["asset_revision"]) is not int or claim["asset_revision"] < 1:
                raise ValueError("native_asset_claim_conflict")
            if identities[(claim["asset_id"], claim["asset_revision"])] != 1:
                raise ValueError("native_asset_claim_ambiguous")
            descriptor = self._committed_claim_descriptor(
                owner,
                conversation_id,
                claim["asset_id"],
                str(claim["asset_revision"]),
                operation,
                candidates[claim["candidate_id"]],
                claim,
                conn=conn,
            )
            entries.append(
                NativeAssetManifestEntryV1(
                    reference_id=reference["reference_id"],
                    reference_revision=str(reference["revision"]),
                    asset_id=descriptor["asset_id"],
                    revision=str(descriptor["asset_revision"]),
                    representation=descriptor["representation"],
                    role=reference["role"],
                    context_enabled=bool(reference["context_enabled"]),
                    hash=descriptor["content_hash"],
                    fidelity_disposition="retained",
                )
            )
        return NativeAssetContextV1(asset_manifest_revision=context.asset_manifest_revision, asset_manifest=tuple(entries))

    def clone_fork_asset_references(
        self,
        owner: Any,
        source_conversation_id: str,
        child_id: str,
        operation_id: str,
        attempt_generation: int,
        *,
        conn: Any,
    ) -> dict[str, str]:
        """Propagate parent native asset claims, candidates, quota intents, and references to ``child_id``.

        Each retained source claim receives an independent child claim (and adopted child candidate +
        confirmed quota intent when backed by a candidate) so ``read_native_asset_context`` continues
        to succeed on the child both before and after deleting the parent conversation.
        """
        self._db.native_forks._require_active_transaction(conn)
        source_refs = conn.execute(
            "SELECT reference_id, claim_id, position, context_enabled, role "
            "FROM native_chat_asset_references "
            "WHERE client_id = ? AND owner_key = ? AND conversation_id = ? "
            "ORDER BY position ASC, reference_id ASC",
            (owner.client_id, owner.owner_key, source_conversation_id),
        ).fetchall()
        if not source_refs:
            return {}

        ts_now = self._db.ctx.utc_now_iso()
        claim_id_map: dict[str, str] = {}
        ref_id_map: dict[str, str] = {}

        for sref in source_refs:
            src_claim_id = str(sref["claim_id"])
            new_claim_id = claim_id_map.get(src_claim_id)
            if new_claim_id is None:
                src_claim = conn.execute(
                    "SELECT * FROM native_chat_asset_claims "
                    "WHERE client_id = ? AND owner_key = ? AND conversation_id = ? AND claim_id = ? AND state = 'live'",
                    (owner.client_id, owner.owner_key, source_conversation_id, src_claim_id),
                ).fetchone()
                if src_claim is None:
                    raise ValueError("native_asset_claim_conflict")

                new_candidate_id: str | None = None
                src_candidate_id = src_claim["candidate_id"]
                if src_candidate_id is not None:
                    src_cand = self._candidate_row(owner.client_id, str(src_candidate_id), conn=conn)
                    if src_cand is None:
                        raise ValueError("native_asset_claim_conflict")
                    new_candidate_id = self._db.ctx.new_uuid()
                    new_ns_id = self._db.ctx.new_uuid().replace("-", "").lower()
                    new_upload_id = f"fork-upload:{new_candidate_id}"
                    new_storage_key = namespace_storage_key(new_ns_id, "sha256:" + str(src_cand["expected_hash"]))
                    conn.execute(
                        "INSERT INTO native_chat_asset_candidates "
                        "(client_id, candidate_id, operation_kind, operation_id, owner_key, attempt_generation, "
                        "storage_namespace_id, upload_id, expected_hash, expected_size_bytes, mime_type, "
                        "representation, storage_key, state, created_at, updated_at) "
                        "VALUES (?, ?, 'native_fork_v1', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'adopted', ?, ?)",
                        (
                            owner.client_id,
                            new_candidate_id,
                            operation_id,
                            owner.owner_key,
                            int(attempt_generation),
                            new_ns_id,
                            new_upload_id,
                            src_cand["expected_hash"],
                            int(src_cand["expected_size_bytes"]),
                            src_cand["mime_type"],
                            src_cand["representation"],
                            new_storage_key,
                            ts_now,
                            ts_now,
                        ),
                    )
                    src_quota = conn.execute(
                        "SELECT size_bytes, state, quota_owner_json FROM native_chat_quota_intents "
                        "WHERE client_id = ? AND candidate_id = ? AND intent_kind = 'reserve'",
                        (owner.client_id, str(src_candidate_id)),
                    ).fetchone()
                    if src_quota is not None:
                        conn.execute(
                            "INSERT INTO native_chat_quota_intents "
                            "(client_id, candidate_id, intent_kind, owner_key, size_bytes, state, "
                            "created_at, updated_at, quota_owner_json) "
                            "VALUES (?, ?, 'reserve', ?, ?, ?, ?, ?, ?)",
                            (
                                owner.client_id,
                                new_candidate_id,
                                owner.owner_key,
                                int(src_quota["size_bytes"]),
                                src_quota["state"],
                                ts_now,
                                ts_now,
                                src_quota["quota_owner_json"],
                            ),
                        )
                    else:
                        conn.execute(
                            "INSERT INTO native_chat_quota_intents "
                            "(client_id, candidate_id, intent_kind, owner_key, size_bytes, state, "
                            "created_at, updated_at) "
                            "VALUES (?, ?, 'reserve', ?, ?, 'confirmed', ?, ?)",
                            (
                                owner.client_id,
                                new_candidate_id,
                                owner.owner_key,
                                int(src_cand["expected_size_bytes"]),
                                ts_now,
                                ts_now,
                            ),
                        )

                new_claim_id = self._db.ctx.new_uuid()
                conn.execute(
                    "INSERT INTO native_chat_asset_claims "
                    "(client_id, claim_id, owner_key, conversation_id, candidate_id, asset_id, "
                    "asset_revision, content_hash, size_bytes, mime_type, representation, state, "
                    "created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'live', ?, ?)",
                    (
                        owner.client_id,
                        new_claim_id,
                        owner.owner_key,
                        child_id,
                        new_candidate_id,
                        src_claim["asset_id"],
                        int(src_claim["asset_revision"]),
                        src_claim["content_hash"],
                        int(src_claim["size_bytes"]),
                        src_claim["mime_type"],
                        src_claim["representation"],
                        ts_now,
                        ts_now,
                    ),
                )
                claim_id_map[src_claim_id] = new_claim_id

            new_ref_id = self._db.ctx.new_uuid()
            ref_id_map[str(sref["reference_id"])] = new_ref_id
            ref_role = sref["role"] or "document_context"
            conn.execute(
                "INSERT INTO native_chat_asset_references "
                "(client_id, reference_id, owner_key, conversation_id, claim_id, position, "
                "revision, context_enabled, role, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)",
                (
                    owner.client_id,
                    new_ref_id,
                    owner.owner_key,
                    child_id,
                    new_claim_id,
                    int(sref["position"]),
                    bool(sref["context_enabled"]),
                    ref_role,
                    ts_now,
                    ts_now,
                ),
            )
        return ref_id_map

    def update_native_asset_context(
        self,
        owner: Any,
        conversation_id: str,
        request: NativeAssetContextUpdateV1,
        *,
        conn: Any,
    ) -> NativeAssetContextV1:
        """Remove one reviewed reference atomically; replacement authority is unqualified."""
        self._db.native_forks._require_active_transaction(conn)
        if not isinstance(request, NativeAssetContextUpdateV1):
            raise ValueError("invalid_native_asset_context_request")
        request = NativeAssetContextUpdateV1.model_validate(request.model_dump(mode="python"))
        if request.action != "remove_from_context":
            raise ValueError("native_asset_context_action_unsupported")
        # Contain tail failures even when the caller catches them inside its larger transaction.
        conn.execute("SAVEPOINT native_asset_context_remove")
        try:
            current = self.read_native_asset_context(owner, conversation_id, conn=conn)
            target = next(
                (entry for entry in current.asset_manifest if entry.reference_id == request.target_reference_id), None
            )
            if (
                current.asset_manifest_revision != request.expected_asset_manifest_revision
                or target is None
                or target.reference_revision != request.expected_reference_revision
                or target.revision != request.expected_asset_revision
            ):
                raise ValueError("stale_native_asset_context")
            result = current
            if target.context_enabled:
                stamp = self._db.ctx.utc_now_iso()
                changed = conn.execute(
                    "UPDATE native_chat_asset_references SET context_enabled = ?,revision = revision + 1,updated_at = ? "
                    "WHERE client_id = ? AND conversation_id = ? AND reference_id = ? AND revision = ? AND context_enabled = ?",
                    (
                        False,
                        stamp,
                        owner.client_id,
                        conversation_id,
                        target.reference_id,
                        int(target.reference_revision),
                        True,
                    ),
                )
                if changed.rowcount != 1:
                    raise ValueError("stale_native_asset_context")
                original = conn.execute(
                    "SELECT native_bundle_json FROM conversations WHERE client_id = ? AND id = ?",
                    (owner.client_id, conversation_id),
                ).fetchone()["native_bundle_json"]
                bundle = json.loads(original)
                bundle["asset_manifest_revision"] = self._db.ctx.new_uuid()
                changed = conn.execute(
                    "UPDATE conversations SET native_bundle_json = ? WHERE client_id = ? AND id = ? "
                    "AND native_bundle_json = ? AND deleted = ?",
                    (
                        json.dumps(bundle, sort_keys=True, separators=(",", ":")),
                        owner.client_id,
                        conversation_id,
                        original,
                        False,
                    ),
                )
                if changed.rowcount != 1:
                    raise ValueError("stale_native_asset_context")
                self._db.message_store._advance_history_version(conn, conversation_id)
                result = self.read_native_asset_context(owner, conversation_id, conn=conn)
            conn.execute("RELEASE SAVEPOINT native_asset_context_remove")
            return result
        except BaseException:
            conn.execute("ROLLBACK TO SAVEPOINT native_asset_context_remove")
            conn.execute("RELEASE SAVEPOINT native_asset_context_remove")
            raise

    def has_conversation_assets(self, conversation_id: str, *, conn: Any) -> bool:
        """Detect asset references or live claims that require native purge fences."""
        identity = (self._db.client_id, conversation_id)
        return conn.execute(
            "SELECT 1 FROM native_chat_asset_claims WHERE client_id = ? AND conversation_id = ? AND state = 'live' "
            "UNION ALL SELECT 1 FROM native_chat_asset_references WHERE client_id = ? AND conversation_id = ? LIMIT 1",
            (*identity, *identity),
        ).fetchone() is not None

    def release_conversation(self, client_id: str, conversation_id: str, *, conn: Any) -> NativeReleasedCandidates:
        """Release the chat's references and claims under the shared purge fences."""
        if client_id != self._db.client_id:
            raise NativeForkStoreError("operation_owner_mismatch")
        self._db.native_forks._require_active_transaction(conn)
        linked = conn.execute(
            "SELECT DISTINCT candidate_id FROM native_chat_asset_claims "
            "WHERE client_id = ? AND conversation_id = ? AND state = 'live' AND candidate_id IS NOT NULL "
            "ORDER BY candidate_id",
            (client_id, conversation_id),
        ).fetchall()
        candidates = {
            row["candidate_id"]: self._candidate_row(client_id, row["candidate_id"], conn=conn)
            for row in linked
        }
        lock = " FOR UPDATE" if self._db.backend_type == BackendType.POSTGRESQL else ""
        claims = conn.execute(
            "SELECT candidate_id, owner_key FROM native_chat_asset_claims "
            "WHERE client_id = ? AND conversation_id = ? AND state = 'live' "
            "ORDER BY claim_id" + lock,  # nosec B608 - fixed backend-only lock suffix.
            (client_id, conversation_id),
        ).fetchall()
        for claim in claims:
            if claim["candidate_id"] is not None:
                candidate = candidates.get(claim["candidate_id"])
                if candidate is None or candidate["owner_key"] != claim["owner_key"] or candidate["state"] != "adopted":
                    raise NativeForkStoreError("native_purge_claim_binding_invalid")

        conn.execute(
            "DELETE FROM native_chat_asset_references WHERE client_id = ? AND conversation_id = ?",
            (client_id, conversation_id),
        )
        changed = conn.execute(
            "UPDATE native_chat_asset_claims SET state = 'released', updated_at = ? "
            "WHERE client_id = ? AND conversation_id = ? AND state = 'live'",
            (self._db._get_current_utc_timestamp_iso(), client_id, conversation_id),
        ).rowcount
        if changed != len(claims):
            raise NativeForkStoreError("native_purge_claims_changed")
        released = []
        for candidate_id, candidate in candidates.items():
            if conn.execute(
                "SELECT 1 FROM native_chat_asset_claims WHERE client_id = ? AND candidate_id = ? AND state = 'live' LIMIT 1",
                (client_id, candidate_id),
            ).fetchone() is None:
                released.append((candidate_id, candidate["attempt_generation"]))
        return NativeReleasedCandidates(tuple(released))

    def _locked_candidate_for_operation(
        self, owner: Any, kind: str, operation_id: str, request_digest: str,
        candidate_id: str, *, conn: Any,
    ) -> tuple[dict[str, Any], Any]:
        if owner.client_id != self._db.client_id:
            raise ValueError("operation_owner_mismatch")
        operation = self._db.native_forks._row(owner, kind, operation_id, conn=conn)
        if operation is None:
            raise ValueError("operation_not_recorded")
        self._db.native_forks._check_identity(operation, owner, request_digest)
        if operation["admission_namespace_id"] is None or operation["admission_epoch"] is None:
            raise ValueError("native_ownership_repair_required")
        original = self._db.native_owners.lock(owner.client_id, conn=conn, create=False)
        if operation["admission_namespace_id"] != original["owner_namespace_id"]:
            raise ValueError("native_owner_namespace_stale")
        candidate = self._candidate_row(owner.client_id, candidate_id, conn=conn)
        if candidate is None or any((candidate["owner_key"] != owner.owner_key,
                                     candidate["operation_kind"] != kind,
                                     candidate["operation_id"] != operation_id)):
            raise ValueError("candidate_not_found")
        return operation, candidate

    def _require_unclaimed(self, owner: Any, candidate_id: str, *, conn: Any) -> None:
        lock = " FOR UPDATE" if self._db.backend_type == BackendType.POSTGRESQL else ""
        claim = conn.execute(
            "SELECT claim_id FROM native_chat_asset_claims "
            "WHERE client_id = ? AND candidate_id = ? AND state = 'live' LIMIT 1" + lock,  # nosec B608 - fixed backend-only lock suffix.
            (owner.client_id, candidate_id),
        ).fetchone()
        if claim is not None:
            raise ValueError("candidate_still_claimed")

    def claim_reclamation(
        self, owner: Any, kind: str, operation_id: str, request_digest: str,
        candidate_id: str, *, now: datetime, conn: Any,
    ) -> NativeReclaimCandidate | None:
        """Fence an abandoned unclaimed candidate before external writer drain."""
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("reclamation_now_must_be_aware")
        now = now.astimezone(timezone.utc)
        operation, candidate = self._locked_candidate_for_operation(
            owner, kind, operation_id, request_digest, candidate_id, conn=conn,
        )
        self.require_unregistered_candidate(owner.client_id, candidate_id, conn=conn)
        if candidate["state"] == "discarded":
            return None
        self._require_unclaimed(owner, candidate_id, conn=conn)
        if candidate["state"] == "adopted" and operation["state"] in {"preparing", "committed"}:
            return None
        if operation["state"] == "preparing":
            lease_text = operation["lease_expires_at"]
            if not isinstance(lease_text, str):
                raise ValueError("operation_lease_invalid")
            try:
                expiry = datetime.fromisoformat(lease_text)
            except ValueError as exc:
                raise ValueError("operation_lease_invalid") from exc
            if expiry.tzinfo is None or expiry.utcoffset() is None:
                raise ValueError("operation_lease_invalid")
            if expiry.astimezone(timezone.utc) > now and candidate["state"] != "reclaiming":
                return None
        if candidate["state"] not in {"reserved", "prepared", "adopted", "reclaiming"}:
            raise ValueError("candidate_state_conflict")
        if candidate["state"] != "reclaiming":
            conn.execute(
                "UPDATE native_chat_asset_candidates SET state = 'reclaiming', updated_at = ? "
                "WHERE client_id = ? AND candidate_id = ? AND state = ?",
                (now.isoformat(), owner.client_id, candidate_id, candidate["state"]),
            )
        return NativeReclaimCandidate(
            candidate_id, candidate["attempt_generation"], "reclaiming",
            candidate["storage_namespace_id"], candidate["upload_id"],
            candidate["expected_hash"], candidate["expected_size_bytes"], candidate["storage_key"],
        )

    def finish_reclamation(
        self, owner: Any, kind: str, operation_id: str, request_digest: str,
        candidate_id: str, generation: int, *, conn: Any,
    ) -> bool:
        """Finalize only after exact byte removal and any quota release confirmation."""
        _, candidate = self._locked_candidate_for_operation(
            owner, kind, operation_id, request_digest, candidate_id, conn=conn,
        )
        self.require_unregistered_candidate(owner.client_id, candidate_id, conn=conn)
        if candidate["attempt_generation"] != generation:
            raise ValueError("stale_reclamation")
        if candidate["state"] == "discarded":
            return False
        if candidate["state"] != "reclaiming":
            raise ValueError("candidate_not_reclaiming")
        self._require_unclaimed(owner, candidate_id, conn=conn)
        quota = conn.execute(
            "SELECT owner_key, size_bytes, state FROM native_chat_quota_intents "
            "WHERE client_id = ? AND candidate_id = ? AND intent_kind = 'reserve'",
            (owner.client_id, candidate_id),
        ).fetchone()
        if quota is not None:
            if quota["owner_key"] != owner.owner_key or quota["size_bytes"] != candidate["expected_size_bytes"]:
                raise ValueError("quota_intent_mismatch")
            released = conn.execute(
                "SELECT owner_key, size_bytes, state FROM native_chat_quota_intents "
                "WHERE client_id = ? AND candidate_id = ? AND intent_kind = 'release'",
                (owner.client_id, candidate_id),
            ).fetchone()
            if released is None or released["state"] != "confirmed":
                raise NativeQuotaReleasePendingError("quota_release_unconfirmed")
            if released["owner_key"] != owner.owner_key or released["size_bytes"] != candidate["expected_size_bytes"]:
                raise ValueError("quota_intent_mismatch")
        updated = conn.execute(
            "UPDATE native_chat_asset_candidates SET state = 'discarded', updated_at = ? "
            "WHERE client_id = ? AND candidate_id = ? AND state = 'reclaiming' AND attempt_generation = ?",
            (self._db.ctx.utc_now_iso(), owner.client_id, candidate_id, generation),
        )
        return updated.rowcount == 1
