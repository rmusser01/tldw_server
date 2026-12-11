"""Owner-bound durable operation receipts for native chat forks."""

from __future__ import annotations

import base64
import binascii
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.Chat.native_fork_schemas import (
    NativeAssetRetentionCommittedV1,
    NativeAssetRetentionRequestV1,
    NativeForkCommittedV1,
    NativeForkRequestV1,
)
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

from .native_ownership_types import NativeAdmission

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

_DATA_URL_IMAGE_RE = re.compile(
    r"^data:(image/[a-zA-Z0-9.+-]+);base64,([A-Za-z0-9+/=\s]+)$"
)


def _decode_data_url_image(data_url: str) -> tuple[bytes, str]:
    """Decode a validated ``data:image/*;base64,...`` string into ``(raw_bytes, mime_type)``."""
    if not isinstance(data_url, str):
        raise ValueError("invalid_image_data_url")
    match = _DATA_URL_IMAGE_RE.match(data_url.strip())
    if not match:
        raise ValueError("invalid_image_data_url")
    mime_type = match.group(1).lower()
    raw_b64 = match.group(2).strip()
    try:
        raw = base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid_image_data_url") from exc
    if not raw:
        raise ValueError("invalid_image_data_url")
    return raw, mime_type


def _build_frozen_behavior_bundle(
    *,
    child_id: str,
    root_id: str,
    parent_conversation_id: str,
    forked_from_message_id: str | None,
    projected: Any,
    asset_manifest: Any = (),
    settings_revision: int = 1,
    temporary: bool = False,
) -> dict[str, Any]:
    """Build the immutable ``native_bundle_json`` stored on a committed native fork child."""
    bundle: dict[str, Any] = {
        "version": 1,
        "state": "ready",
        "required_projection_version": "native-fork-v1",
        "settings_revision": settings_revision,
        "asset_manifest_revision": "1",
        "temporary": bool(temporary),
        "lineage": {
            "root_id": root_id,
            "parent_conversation_id": parent_conversation_id,
            "forked_from_message_id": forked_from_message_id,
        },
        "retained_assets": [
            asset.model_dump(mode="json") if hasattr(asset, "model_dump") else dict(asset)
            for asset in asset_manifest
        ],
    }
    binding = getattr(projected, "binding", None)
    snapshot_json = getattr(projected, "snapshot_json", None)
    if binding is not None:
        binding_dump = (
            binding.model_dump(mode="json")
            if hasattr(binding, "model_dump")
            else dict(binding)
        )
        bundle["assistant_binding"] = {
            **binding_dump,
            "child_id": child_id,
            "assistant_id": f"snapshot:{child_id}",
            "settings_revision": settings_revision,
        }
        if isinstance(snapshot_json, str) and snapshot_json:
            bundle["behavior_snapshot"] = json.loads(snapshot_json)
    return bundle


class NativeForkStoreError(ValueError):
    """A stable native-fork storage failure that callers can inspect by code."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class NativeOperationResult:
    """Durable outcome; committed operations carry an immutable validated receipt."""

    state: str
    child_conversation_id: str | None = None
    receipt: NativeForkCommittedV1 | NativeAssetRetentionCommittedV1 | None = None


@dataclass(frozen=True)
class NativeAttempt:
    """Generation-fenced preparation lease for one accepted operation."""

    generation: int
    lease_expires_at: str


class NativeForkStore:
    """Keep operation identity in the owning ChaCha transaction."""

    def __init__(self, db: CharactersRAGDB) -> None:
        self._db = db

    def _row(self, owner: Any, kind: str, operation_id: str, *, conn: Any) -> dict[str, Any] | None:
        """Lock and read an operation only within the caller's owned transaction."""
        query = (
            "SELECT * FROM native_chat_operations WHERE client_id = ? AND operation_kind = ? "
            "AND operation_id = ? FOR UPDATE"
            if self._db.backend_type == BackendType.POSTGRESQL
            else "SELECT * FROM native_chat_operations WHERE client_id = ? AND operation_kind = ? "
            "AND operation_id = ?"
        )
        result = conn.execute(
            query,
            (owner.client_id, kind, operation_id),
        ).fetchone()
        return dict(result) if result else None

    def _require_active_transaction(self, conn: Any) -> None:
        """Require the actual owning transaction before atomic native installation."""
        if self._db.backend_type == BackendType.POSTGRESQL:
            state = self._db._connection_state()
            active = (
                getattr(conn, "_db", None) is self._db
                and getattr(conn, "_connection", None) is getattr(state, "conn", None)
                and getattr(state, "tx_depth", 0) > 0
            )
        else:
            active = conn is self._db.get_connection() and conn.in_transaction
        if not active:
            raise NativeForkStoreError("active_transaction_required")

    def lock_open_workspace(self, owner: Any, *, conn: Any) -> None:
        """After the operation lock, serialize native admission with workspace closure."""
        if owner.scope.kind == "global":
            return
        workspace_lock = " FOR UPDATE" if self._db.backend_type == BackendType.POSTGRESQL else ""
        workspace = conn.execute(
            "SELECT id FROM workspaces WHERE id = ? AND client_id = ? AND deleted = ? "
            "AND system_operation_state IS NULL AND native_chat_admission_closed = ?"
            + workspace_lock,  # nosec B608 - fixed backend-only lock suffix.
            (owner.scope.workspace_id, owner.client_id, False, False),
        ).fetchone()
        if workspace is None:
            raise NativeForkStoreError("workspace_native_unavailable")

    @staticmethod
    def _check_identity(row: dict[str, Any], owner: Any, digest: str, canonical_json: str | None = None) -> None:
        """Reject replay of a key with different owner, scope, or request bytes."""
        scope = owner.scope
        if (
            row["owner_key"] != owner.owner_key
            or row["scope_type"] != scope.kind
            or row["workspace_id"] != scope.workspace_id
        ):
            raise NativeForkStoreError("operation_owner_mismatch")
        if row["request_digest"] != digest or (
            canonical_json is not None
            and row["canonical_request_json"] is not None
            and row["canonical_request_json"] != canonical_json
        ):
            raise NativeForkStoreError("operation_id_conflict")

    @staticmethod
    def _result(row: dict[str, Any] | None) -> NativeOperationResult:
        """Convert a stored operation row to its stable public receipt shape."""
        if row is None:
            return NativeOperationResult("not_recorded")
        receipt = None
        if row["state"] == "committed" and row["operation_kind"] == "native_fork_v1":
            from tldw_Server_API.app.core.Chat.native_fork_projection import native_fork_request_digest

            try:
                request = NativeForkRequestV1.model_validate_json(row["canonical_request_json"])
                receipt = NativeForkCommittedV1.model_validate_json(row["result_json"])
                source_ids = {member.id for member in request.input.selection.messages}
                if (
                    native_fork_request_digest(request) != row["request_digest"]
                    or request.request_digest != row["request_digest"]
                    or request.operation_id != row["operation_id"]
                    or request.owner_key != row["owner_key"]
                    or request.scope.kind != row["scope_type"]
                    or request.scope.workspace_id != row["workspace_id"]
                    or request.source_conversation_id != row["source_conversation_id"]
                    or receipt.operation_id != row["operation_id"]
                    or receipt.owner_key != row["owner_key"]
                    or receipt.projection_version != row["projection_version"]
                    or receipt.child_id != row["child_conversation_id"]
                    or receipt.child_id == request.source_conversation_id
                    or set(receipt.message_map) != source_ids
                    or source_ids.intersection(receipt.message_map.values())
                ):
                    raise ValueError("receipt_binding_mismatch")
            except (ValueError, TypeError) as exc:
                raise NativeForkStoreError("operation_receipt_invalid") from exc
        elif row["state"] == "committed" and row["operation_kind"] == "native_asset_retention_v1":
            from tldw_Server_API.app.core.Chat.native_fork_projection import native_asset_retention_request_digest

            try:
                request = NativeAssetRetentionRequestV1.model_validate_json(row["canonical_request_json"])
                receipt = NativeAssetRetentionCommittedV1.model_validate_json(row["result_json"])
                if (
                    native_asset_retention_request_digest(request) != row["request_digest"]
                    or request.request_digest != row["request_digest"]
                    or request.operation_id != row["operation_id"]
                    or request.owner_key != row["owner_key"]
                    or request.scope.kind != row["scope_type"]
                    or request.scope.workspace_id != row["workspace_id"]
                    or request.source_conversation_id != row["source_conversation_id"]
                    or request.source_conversation_id != row["child_conversation_id"]
                    or receipt.operation_id != row["operation_id"]
                    or receipt.owner_key != row["owner_key"]
                    or receipt.projection_version != row["projection_version"]
                    or set(receipt.asset_map) != {asset.reference_id for asset in request.asset_manifest}
                ):
                    raise ValueError("receipt_binding_mismatch")
                descriptors = {}
                for asset in request.asset_manifest:
                    retained = receipt.asset_map[asset.reference_id]
                    identity = (retained.asset_id, retained.revision)
                    descriptor = (asset.hash, asset.representation, asset.fidelity_disposition)
                    if identity in descriptors and descriptors[identity] != descriptor:
                        raise ValueError("receipt_asset_alias_mismatch")
                    descriptors[identity] = descriptor
            except (ValueError, TypeError) as exc:
                raise NativeForkStoreError("operation_receipt_invalid") from exc
        return NativeOperationResult(row["state"], row["child_conversation_id"], receipt)

    def read_retention_source_revision(self, owner: Any, conversation_id: str, *, conn: Any) -> str:
        """Capture an ordinary source precondition, never native manifest readiness."""
        self._require_active_transaction(conn)
        if owner.client_id != self._db.client_id:
            raise NativeForkStoreError("operation_owner_mismatch")
        if not isinstance(conversation_id, str) or not 1 <= len(conversation_id) <= 256:
            raise NativeForkStoreError("invalid_native_asset_identity")
        if owner.owner_key is None:
            raise NativeForkStoreError("operation_owner_mismatch")
        namespace = self._db.message_store._history_owner_key(owner.client_id, owner.owner_key)
        self.lock_open_workspace(owner, conn=conn)
        lock = " FOR UPDATE" if self._db.backend_type == BackendType.POSTGRESQL else ""
        query = (
            "SELECT source_incarnation_id,scope_type,workspace_id,version,history_version,required_projection_version,"  # nosec B608 - fixed lock suffix; all values bound.
            "native_bundle_json,native_creation_operation_kind,native_creation_operation_id "
            "FROM conversations WHERE client_id = ? AND id = ? AND deleted = ?" + lock
        )
        params = (owner.client_id, conversation_id, False)
        row = conn.execute(query, params).fetchone()
        if row is None:
            raise NativeForkStoreError("native_retention_source_unavailable")
        before = dict(row)
        if not isinstance(before["source_incarnation_id"], str) or not before["source_incarnation_id"]:
            raise NativeForkStoreError("native_retention_source_unavailable")
        if (
            before["scope_type"] != owner.scope.kind
            or before["workspace_id"] != owner.scope.workspace_id
            or any(
                before[field] is not None
                for field in (
                    "required_projection_version",
                    "native_bundle_json",
                    "native_creation_operation_kind",
                    "native_creation_operation_id",
                )
            )
        ):
            raise NativeForkStoreError("native_retention_source_unsupported")
        snapshot, _ = self._db.message_store._read_history_snapshot(
            conversation_id,
            owner_client_id=owner.client_id,
            owner_key=namespace,
            projection_id=None,
            conn=conn,
        )
        after = conn.execute(query, params).fetchone()
        if after is None or dict(after) != before:
            raise NativeForkStoreError("stale_retention_source")
        if (
            conn.execute(
                "SELECT 1 FROM native_chat_asset_claims WHERE client_id = ? AND conversation_id = ? "
                "UNION ALL SELECT 1 FROM native_chat_asset_references WHERE client_id = ? AND conversation_id = ? LIMIT 1",
                (owner.client_id, conversation_id, owner.client_id, conversation_id),
            ).fetchone()
            is not None
        ):
            raise NativeForkStoreError("native_retention_source_unsupported")
        return self._db.message_store._history_digest(
            [
                "tldw-ordinary-retention-source",
                1,
                owner.client_id,
                namespace,
                [owner.scope.kind, owner.scope.workspace_id],
                conversation_id,
                before["source_incarnation_id"],
                [snapshot.fences.conversation, snapshot.fences.history, snapshot.fences.settings],
                snapshot.source_digest,
                snapshot.storage_context_digest,
            ]
        )

    def reserve_retention_operation(
        self,
        owner: Any,
        request: NativeAssetRetentionRequestV1,
        *,
        admission: NativeAdmission | None = None,
        conn: Any,
    ) -> NativeOperationResult:
        """Reserve frozen metadata; lookup recovery precedes source re-admission."""
        from tldw_Server_API.app.core.Chat.native_fork_projection import native_asset_retention_request_digest

        self._require_active_transaction(conn)
        if not isinstance(request, NativeAssetRetentionRequestV1):
            raise NativeForkStoreError("invalid_retention_request")
        if owner.client_id != self._db.client_id:
            raise NativeForkStoreError("operation_owner_mismatch")
        kind = "native_asset_retention_v1"
        if self._db.native_owners.is_erased_key(owner.client_id, kind, request.operation_id, conn=conn):
            return NativeOperationResult("gone")
        request = NativeAssetRetentionRequestV1.model_validate(request.model_dump(mode="json"))
        if request.owner_key != owner.owner_key or request.scope != owner.scope:
            raise NativeForkStoreError("operation_owner_mismatch")
        if native_asset_retention_request_digest(request) != request.request_digest:
            raise NativeForkStoreError("operation_id_conflict")
        canonical = json.dumps(
            request.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
        conn.execute("SAVEPOINT native_retention_reservation")
        try:
            result = self.reserve_operation(
                owner, kind, request.operation_id, request.request_digest, request.model_dump(mode="json"),
                admission=admission, source_conversation_id=request.source_conversation_id, conn=conn,
            )
            if result.state == "preparing":
                row = self._row(owner, kind, request.operation_id, conn=conn)
                if row is None:
                    raise NativeForkStoreError("operation_reservation_missing")
                self._require_operation_admission(owner, row, conn=conn)
                if (
                    row["canonical_request_json"] != canonical
                    or row["source_conversation_id"] != request.source_conversation_id
                    or row["projection_version"] != "native-fork-v1"
                ):
                    raise NativeForkStoreError("retention_source_binding_mismatch")
                current = self.read_retention_source_revision(owner, request.source_conversation_id, conn=conn)
                if current != request.expected_asset_manifest_revision:
                    raise NativeForkStoreError("stale_retention_source")
            conn.execute("RELEASE SAVEPOINT native_retention_reservation")
            return result
        except BaseException:
            conn.execute("ROLLBACK TO SAVEPOINT native_retention_reservation")
            conn.execute("RELEASE SAVEPOINT native_retention_reservation")
            raise

    def reserve_operation(
        self, owner: Any, kind: str, operation_id: str, request_digest: str,
        canonical_request: Any, *, conn: Any, admission: NativeAdmission | None = None,
        source_conversation_id: str | None = None,
    ) -> NativeOperationResult:
        """Reserve one immutable owner/key/request identity; replay returns its receipt."""
        self._require_active_transaction(conn)
        if kind not in {"native_fork_v1", "native_asset_retention_v1"}:
            raise NativeForkStoreError("unsupported_operation_kind")
        if self._db.native_owners.is_erased_key(owner.client_id, kind, operation_id, conn=conn):
            return NativeOperationResult("gone")
        row = self._row(owner, kind, operation_id, conn=conn)
        # Erasure may have transferred this key while the operation lock waited.
        if self._db.native_owners.is_erased_key(owner.client_id, kind, operation_id, conn=conn):
            return NativeOperationResult("gone")
        canonical_json = json.dumps(canonical_request, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        if row is not None:
            self._check_identity(row, owner, request_digest, canonical_json)
            return self.resolve_operation(owner, kind, operation_id, request_digest, conn=conn)
        if not isinstance(admission, NativeAdmission):
            raise NativeForkStoreError("native_owner_admission_required")
        if admission.client_id != owner.client_id:
            raise NativeForkStoreError("native_owner_mismatch")
        now = self._db.ctx.utc_now_iso()
        key = (owner.client_id, kind, operation_id)
        conn.execute("SAVEPOINT native_new_operation")
        try:
            inserted = conn.execute(
                "INSERT INTO native_chat_operations "
                "(client_id,operation_kind,operation_id,owner_key,scope_type,workspace_id,request_digest,"
                "canonical_request_json,projection_version,state,admission_epoch,admission_namespace_id,"
                "source_conversation_id,created_at,updated_at) "
                "SELECT ?,?,?,?,?,?,?,?,'native-fork-v1','preparing',?,?,?,?,? "
                "WHERE NOT EXISTS (SELECT 1 FROM native_chat_operations WHERE client_id=? AND operation_kind=? AND operation_id=?) "
                "ON CONFLICT (client_id,operation_kind,operation_id) DO NOTHING",
                (*key, owner.owner_key, owner.scope.kind, owner.scope.workspace_id, request_digest, canonical_json,
                 admission.epoch, admission.owner_namespace_id, source_conversation_id, now, now, *key),
            )
            row = self._row(owner, kind, operation_id, conn=conn)
            if inserted.rowcount == 1:
                self._db.native_owners.lock(owner.client_id, conn=conn, create=False)
            if self._db.native_owners.is_erased_key(*key, conn=conn):
                conn.execute("ROLLBACK TO SAVEPOINT native_new_operation")
                return NativeOperationResult("gone")
            if row is None:
                raise NativeForkStoreError("operation_reservation_missing")
            self._check_identity(row, owner, request_digest, canonical_json)
            if inserted.rowcount:
                self._require_operation_admission(owner, row, conn=conn)
                self.lock_open_workspace(owner, conn=conn)
                return self._result(row)
            return self.resolve_operation(owner, kind, operation_id, request_digest, conn=conn)
        except BaseException:
            conn.execute("ROLLBACK TO SAVEPOINT native_new_operation")
            raise
        finally:
            conn.execute("RELEASE SAVEPOINT native_new_operation")

    def resolve_operation(
        self,
        owner: Any,
        kind: str,
        operation_id: str,
        request_digest: str,
        *,
        conn: Any,
    ) -> NativeOperationResult:
        """Resolve accepted keys before looking at any mutable source conversation."""
        if self._db.native_owners.is_erased_key(owner.client_id, kind, operation_id, conn=conn):
            return NativeOperationResult("gone")
        row = self._row(owner, kind, operation_id, conn=conn)
        if self._db.native_owners.is_erased_key(owner.client_id, kind, operation_id, conn=conn):
            return NativeOperationResult("gone")
        if row is None:
            return NativeOperationResult("not_recorded")
        self._check_identity(row, owner, request_digest)
        if row["state"] == "committed" and kind == "native_asset_retention_v1":
            # Refuse a substituted retention target before lifecycle mutation.
            self._result(row)
        child_id = row["child_conversation_id"]
        if row["state"] == "committed" and not child_id:
            raise NativeForkStoreError("operation_receipt_incomplete")
        if row["state"] == "committed" and child_id:
            child = conn.execute(
                "SELECT deleted, workspace_id, required_projection_version, "
                "native_creation_operation_kind, native_creation_operation_id "
                "FROM conversations WHERE id = ? AND client_id = ?",
                (child_id, owner.client_id),
            ).fetchone()
            if child is None or child["deleted"]:
                conn.execute(
                    "UPDATE native_chat_operations SET state = 'gone', result_json = NULL, "
                    "terminal_reason = 'child_deleted', updated_at = ? "
                    "WHERE client_id = ? AND operation_kind = ? AND operation_id = ?",
                    (self._db.ctx.utc_now_iso(), owner.client_id, kind, operation_id),
                )
                row["state"] = "gone"
                row["result_json"] = None
            else:
                if (
                    child["workspace_id"] != row["workspace_id"]
                    or child["required_projection_version"] != row["projection_version"]
                ):
                    raise NativeForkStoreError("operation_child_scope_mismatch")
                if kind == "native_fork_v1" and (
                    child["native_creation_operation_kind"] != kind
                    or child["native_creation_operation_id"] != operation_id
                ):
                    raise NativeForkStoreError("operation_child_binding_mismatch")
                if row["workspace_id"] is not None:
                    workspace = conn.execute(
                        "SELECT deleted, native_chat_admission_closed, system_operation_state "
                        "FROM workspaces WHERE id = ? AND client_id = ?",
                        (row["workspace_id"], owner.client_id),
                    ).fetchone()
                    if (
                        workspace is None
                        or workspace["deleted"]
                        or workspace["native_chat_admission_closed"]
                        or workspace["system_operation_state"] is not None
                    ):
                        raise NativeForkStoreError("workspace_native_unavailable")
        return self._result(row)

    def claim_retention_attempt(
        self,
        owner: Any,
        request: NativeAssetRetentionRequestV1,
        *,
        admission: NativeAdmission | None = None,
        conn: Any,
    ) -> NativeAttempt | NativeOperationResult:
        """Grant preparation only after original-source admission; publish no assets."""
        self._require_active_transaction(conn)
        conn.execute("SAVEPOINT native_retention_attempt")
        try:
            result = self.reserve_retention_operation(owner, request, admission=admission, conn=conn)
            if result.state == "preparing":
                # Lock waits and source reads must not consume the new lease's lifetime.
                now = datetime.now(timezone.utc)
                result = self.claim_attempt(
                    owner,
                    "native_asset_retention_v1",
                    request.operation_id,
                    request.request_digest,
                    now=now,
                    conn=conn,
                )
            conn.execute("RELEASE SAVEPOINT native_retention_attempt")
            return result
        except BaseException:
            conn.execute("ROLLBACK TO SAVEPOINT native_retention_attempt")
            conn.execute("RELEASE SAVEPOINT native_retention_attempt")
            raise

    def _require_operation_admission(self, owner: Any, row: dict[str, Any], *, conn: Any) -> None:
        """After operation locking, enforce its persisted original admission epoch."""
        if row["admission_epoch"] is None or row["admission_namespace_id"] is None:
            raise NativeForkStoreError("native_ownership_repair_required")
        self._db.native_owners.require_open(
            NativeAdmission(owner.client_id, row["admission_epoch"], row["admission_namespace_id"]), conn=conn,
        )

    def claim_attempt(
        self,
        owner: Any,
        kind: str,
        operation_id: str,
        request_digest: str,
        *,
        now: datetime,
        conn: Any,
    ) -> NativeAttempt | NativeOperationResult:
        """Assign a generation only after the prior lease and candidates are settled."""
        if now.tzinfo is None or now.utcoffset() is None:
            raise NativeForkStoreError("attempt_now_must_be_aware")
        now = now.astimezone(timezone.utc)
        if self._db.native_owners.is_erased_key(owner.client_id, kind, operation_id, conn=conn):
            return NativeOperationResult("gone")
        row = self._row(owner, kind, operation_id, conn=conn)
        if self._db.native_owners.is_erased_key(owner.client_id, kind, operation_id, conn=conn):
            return NativeOperationResult("gone")
        if row is None:
            return NativeOperationResult("not_recorded")
        self._check_identity(row, owner, request_digest)
        if row["state"] != "preparing":
            return self.resolve_operation(owner, kind, operation_id, request_digest, conn=conn)
        self._require_operation_admission(owner, row, conn=conn)
        if type(row["attempt_generation"]) is not int or row["attempt_generation"] < 0:
            raise NativeForkStoreError("operation_generation_invalid")
        lease_text = row["lease_expires_at"]
        if lease_text is not None:
            try:
                expiry = datetime.fromisoformat(lease_text)
            except ValueError as exc:
                raise NativeForkStoreError("operation_lease_invalid") from exc
            if expiry.tzinfo is None or expiry.utcoffset() is None:
                raise NativeForkStoreError("operation_lease_invalid")
            if expiry.astimezone(timezone.utc) > now:
                return NativeOperationResult("pending")
        self.lock_open_workspace(owner, conn=conn)
        candidate = conn.execute(
            "SELECT 1 FROM native_chat_asset_candidates WHERE client_id = ? "
            "AND operation_kind = ? AND operation_id = ? AND state <> 'discarded' LIMIT 1",
            (owner.client_id, kind, operation_id),
        ).fetchone()
        if candidate is not None:
            return NativeOperationResult("reconciliation_required")
        generation = row["attempt_generation"] + 1
        lease_expires_at = (now + timedelta(seconds=300)).isoformat()
        updated = conn.execute(
            "UPDATE native_chat_operations SET attempt_generation = ?, lease_expires_at = ?, "
            "updated_at = ? WHERE client_id = ? AND operation_kind = ? AND operation_id = ? "
            "AND state = 'preparing' AND attempt_generation = ? AND admission_epoch = ? AND admission_namespace_id = ?",
            (
                generation,
                lease_expires_at,
                now.isoformat(),
                owner.client_id,
                kind,
                operation_id,
                row["attempt_generation"],
                row["admission_epoch"],
                row["admission_namespace_id"],
            ),
        )
        if updated.rowcount != 1:
            return NativeOperationResult("pending")
        return NativeAttempt(generation, lease_expires_at)

    def commit_rich_fork(
        self,
        owner: Any,
        request: NativeForkRequestV1,
        attempt: NativeAttempt,
        *,
        now: datetime,
        conn: Any,
        temporary: bool = False,
    ) -> NativeOperationResult:
        """Public ADR-050 H2 atomic fork commit supporting assets, snapshots, and fork-of-fork lineage."""
        return self.commit_fork(
            owner,
            request,
            attempt,
            now=now,
            conn=conn,
            allow_rich_fork=True,
            temporary=temporary,
        )

    def _validate_commit_attempt(
        self,
        owner: Any,
        request: NativeForkRequestV1,
        row: dict[str, Any],
        attempt: NativeAttempt,
        *,
        now: datetime,
        conn: Any,
        allow_rich_fork: bool,
    ) -> None:
        """Verify attempt lease, workspace admission, and pending candidate reconciliation."""
        if now.tzinfo is None or now.utcoffset() is None:
            raise NativeForkStoreError("attempt_now_must_be_aware")
        try:
            expiry = datetime.fromisoformat(row["lease_expires_at"])
        except (TypeError, ValueError) as exc:
            raise NativeForkStoreError("operation_lease_invalid") from exc
        if expiry.tzinfo is None or expiry.utcoffset() is None:
            raise NativeForkStoreError("operation_lease_invalid")
        if (
            type(attempt.generation) is not int
            or attempt.generation < 1
            or attempt.generation != row["attempt_generation"]
            or attempt.lease_expires_at != row["lease_expires_at"]
            or expiry <= now.astimezone(timezone.utc)
        ):
            raise NativeForkStoreError("stale_attempt")
        self.lock_open_workspace(owner, conn=conn)
        candidate = conn.execute(
            "SELECT 1 FROM native_chat_asset_candidates WHERE client_id = ? "
            "AND operation_kind = 'native_fork_v1' AND operation_id = ? AND state <> 'discarded' LIMIT 1",
            (owner.client_id, request.operation_id),
        ).fetchone()
        if candidate is not None:
            raise NativeForkStoreError("reconciliation_required")
        if not allow_rich_fork and request.asset_manifest:
            raise NativeForkStoreError("unsupported_native_fork_assets")

    def _write_fork_messages(
        self,
        owner: Any,
        request: NativeForkRequestV1,
        child_id: str,
        messages: Any,
        message_map: dict[str, str],
        call_map: dict[str, str],
        *,
        allow_rich_fork: bool,
        wire_json: Any,
        conn: Any,
    ) -> None:
        """Persist remapped fork messages, decoded images, metadata, and history provenance."""
        parent = None
        for item in messages:
            mid = message_map[item["id"]]
            extra = wire_json(item["extra_metadata"])
            calls = wire_json(item["tool_calls"])
            for call in calls:
                call["id"] = call_map[call["id"]]
            if "tool_call_id" in extra:
                extra["tool_call_id"] = call_map[extra["tool_call_id"]]
            text = item["message"]
            if not text and item["role"] == "tool":
                text = "[empty tool result]"
                extra["content_placeholder_reason"] = "empty_tool_result"
            decoded_images: list[dict[str, Any]] = []
            if allow_rich_fork and item.get("images"):
                for data_url in item["images"]:
                    try:
                        img_bytes, img_mime = _decode_data_url_image(data_url)
                    except ValueError as exc:
                        raise NativeForkStoreError("invalid_native_fork_image") from exc
                    decoded_images.append({"data": img_bytes, "mime": img_mime})
            msg_payload: dict[str, Any] = {
                "id": mid,
                "conversation_id": child_id,
                "sender": item["role"],
                "content": text or "[tool_call]",
                "parent_message_id": parent,
                "client_id": owner.client_id,
            }
            if decoded_images:
                msg_payload["images"] = decoded_images
            if self._db.add_message(msg_payload, conn=conn) != mid:
                raise NativeForkStoreError("message_write_failed")
            if not text:
                if (
                    conn.execute(
                        "UPDATE messages SET content = '' WHERE id = ? AND conversation_id = ?", (mid, child_id)
                    ).rowcount
                    != 1
                ):
                    raise NativeForkStoreError("message_write_failed")
            if (calls or extra) and not self._db.add_message_metadata(
                mid, tool_calls=calls or None, extra=extra or None, conn=conn
            ):
                raise NativeForkStoreError("metadata_write_failed")
            authority = {
                "version": 1,
                "interpretation": {"kind": "parent_graph_v1"},
                "settled": True,
                "native_fork": {
                    "operation_id": request.operation_id,
                    "owner_key": owner.owner_key,
                    "conversation_id": child_id,
                },
            }
            if (
                conn.execute(
                    "UPDATE messages SET history_admission_json = ? WHERE id = ? AND conversation_id = ?",
                    (json.dumps(authority, sort_keys=True, separators=(",", ":")), mid, child_id),
                ).rowcount
                != 1
            ):
                raise NativeForkStoreError("provenance_write_failed")
            parent = mid

    def _finalize_fork_child(
        self,
        owner: Any,
        request: NativeForkRequestV1,
        attempt: NativeAttempt,
        child_id: str,
        fork_root_id: str,
        forked_from_message_id: str | None,
        projected: Any,
        effective_assets: Any,
        message_map: dict[str, str],
        *,
        operation_row: dict[str, Any],
        canonical_request: str,
        allow_rich_fork: bool,
        temporary: bool,
        conn: Any,
    ) -> NativeOperationResult:
        """Persist snapshot, settings, retained asset claims/references, bundle, and commit receipt."""
        if allow_rich_fork and projected.binding is not None and projected.snapshot_json:
            self._db.conversation_resume_store.put_behavior_snapshot_json(
                child_id,
                projected.snapshot_json,
                conn=conn,
            )
        settings = json.loads(projected.settings_json)
        if "pinnedMessageIds" in settings:
            settings["pinnedMessageIds"] = [message_map[mid] for mid in settings["pinnedMessageIds"]]
        if not self._db.upsert_conversation_settings(child_id, settings, conn=conn, expected_settings_version=0):
            raise NativeForkStoreError("settings_write_failed")
        ref_id_map: dict[str, str] = {}
        if allow_rich_fork:
            ref_id_map = self._db.native_assets.clone_fork_asset_references(
                owner,
                request.source_conversation_id,
                child_id,
                request.operation_id,
                attempt.generation,
                conn=conn,
            )
        remapped_assets = []
        for entry in effective_assets:
            if hasattr(entry, "reference_id") and entry.reference_id in ref_id_map:
                remapped_assets.append(entry.model_copy(update={"reference_id": ref_id_map[entry.reference_id]}))
            elif isinstance(entry, dict) and entry.get("reference_id") in ref_id_map:
                remapped_assets.append({**entry, "reference_id": ref_id_map[entry["reference_id"]]})
            else:
                remapped_assets.append(entry)
        bundle = (
            _build_frozen_behavior_bundle(
                child_id=child_id,
                root_id=fork_root_id,
                parent_conversation_id=request.source_conversation_id,
                forked_from_message_id=forked_from_message_id,
                projected=projected,
                asset_manifest=remapped_assets,
                settings_revision=1,
                temporary=temporary,
            )
            if allow_rich_fork
            else {
                "version": 1,
                "state": "ready",
                "required_projection_version": "native-fork-v1",
                "settings_revision": 1,
                "asset_manifest_revision": "1",
            }
        )
        bundle_str = json.dumps(bundle, sort_keys=True, separators=(",", ":"))
        if allow_rich_fork and projected.binding is not None:
            updated_child = conn.execute(
                "UPDATE conversations SET required_projection_version = 'native-fork-v1', "
                "native_creation_operation_kind = 'native_fork_v1', native_creation_operation_id = ?, "
                "native_bundle_json = ?, assistant_kind = 'character', assistant_id = ? "
                "WHERE id = ? AND client_id = ?",
                (request.operation_id, bundle_str, f"snapshot:{child_id}", child_id, owner.client_id),
            )
        else:
            updated_child = conn.execute(
                "UPDATE conversations SET required_projection_version = 'native-fork-v1', "
                "native_creation_operation_kind = 'native_fork_v1', native_creation_operation_id = ?, "
                "native_bundle_json = ? WHERE id = ? AND client_id = ?",
                (request.operation_id, bundle_str, child_id, owner.client_id),
            )
        if updated_child.rowcount != 1:
            raise NativeForkStoreError("child_protection_write_failed")
        receipt = NativeForkCommittedV1(
            state="committed",
            operation_id=request.operation_id,
            owner_key=owner.owner_key,
            child_id=child_id,
            message_map=message_map,
        )
        if (
            conn.execute(
                "UPDATE native_chat_operations SET state = 'committed', source_conversation_id = ?, child_conversation_id = ?, "
                "result_json = ?, updated_at = ? WHERE client_id = ? AND operation_kind = 'native_fork_v1' "
                "AND operation_id = ? AND state = 'preparing' AND attempt_generation = ? AND lease_expires_at = ? "
                "AND admission_epoch = ? AND admission_namespace_id = ? AND request_digest = ? AND canonical_request_json = ?",
                (
                    request.source_conversation_id,
                    child_id,
                    receipt.model_dump_json(),
                    self._db.ctx.utc_now_iso(),
                    owner.client_id,
                    request.operation_id,
                    attempt.generation,
                    attempt.lease_expires_at,
                    operation_row["admission_epoch"],
                    operation_row["admission_namespace_id"],
                    request.request_digest,
                    canonical_request,
                ),
            ).rowcount
            != 1
        ):
            raise NativeForkStoreError("operation_commit_conflict")
        return NativeOperationResult("committed", child_id, receipt)

    def commit_fork(
        self,
        owner: Any,
        request: NativeForkRequestV1,
        attempt: NativeAttempt,
        *,
        now: datetime,
        conn: Any,
        allow_rich_fork: bool = False,
        temporary: bool = False,
    ) -> NativeOperationResult:
        """Insert a retained native fork child in the caller's transaction.

        Resolve original receipts before mutable-source or attempt checks.
        When ``allow_rich_fork`` is False (default, preserved for H1/groundwork callers),
        assets, source bundles, and character snapshots remain gated.
        When ``allow_rich_fork`` is True (ADR-050 H2 public path via ``commit_rich_fork``),
        embedded images, asset manifests, frozen character/persona snapshots, and
        fork-of-fork lineage are retained atomically.
        """
        from tldw_Server_API.app.core.Chat.history_selection import _wire_json
        from tldw_Server_API.app.core.Chat.native_fork_projection import (
            _embedded_asset_manifest,
            native_fork_request_digest,
            project_native_fork_context,
            project_native_fork_messages,
        )

        self._require_active_transaction(conn)
        if owner.client_id != self._db.client_id:
            raise NativeForkStoreError("operation_owner_mismatch")
        if self._db.native_owners.is_erased_key(owner.client_id, "native_fork_v1", request.operation_id, conn=conn):
            return NativeOperationResult("gone")
        request = NativeForkRequestV1.model_validate(request.model_dump(mode="json"))
        if request.owner_key != owner.owner_key or request.scope != owner.scope:
            raise NativeForkStoreError("operation_owner_mismatch")
        if native_fork_request_digest(request) != request.request_digest:
            raise NativeForkStoreError("operation_id_conflict")
        canonical = json.dumps(
            request.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
        row = self._row(owner, "native_fork_v1", request.operation_id, conn=conn)
        if self._db.native_owners.is_erased_key(owner.client_id, "native_fork_v1", request.operation_id, conn=conn):
            return NativeOperationResult("gone")
        if row is None:
            return NativeOperationResult("not_recorded")
        self._check_identity(row, owner, request.request_digest, canonical)
        result = self.resolve_operation(
            owner, "native_fork_v1", request.operation_id, request.request_digest, conn=conn
        )
        if result.state != "preparing":
            return result
        self._require_operation_admission(owner, row, conn=conn)
        self._validate_commit_attempt(
            owner, request, row, attempt, now=now, conn=conn, allow_rich_fork=allow_rich_fork
        )
        selection = request.input.selection
        view = {
            "view_session_id": "native-fork-commit-v1",
            "owner_key": owner.owner_key,
            "conversation_id": request.source_conversation_id,
            "interpretation": selection.interpretation.model_dump(mode="json"),
            "cursor": selection.cursor.model_dump(mode="json"),
            "selection_revision": selection.selection_revision,
        }
        state, _, rows = self._db.message_store.read_native_fork_source(
            view,
            owner_client_id=owner.client_id,
            owner_key=owner.owner_key,
            scope_type=owner.scope.kind,
            workspace_id=owner.scope.workspace_id,
            conn=conn,
        )
        source = conn.execute(
            "SELECT root_id, required_projection_version, native_bundle_json, native_creation_operation_kind, "
            "native_creation_operation_id FROM conversations WHERE id = ? AND client_id = ?",
            (request.source_conversation_id, owner.client_id),
        ).fetchone()
        if source is None:
            raise NativeForkStoreError("unsupported_native_fork_source_bundle")
        if not allow_rich_fork and any(
            source[key] is not None
            for key in (
                "required_projection_version",
                "native_bundle_json",
                "native_creation_operation_kind",
                "native_creation_operation_id",
            )
        ):
            raise NativeForkStoreError("unsupported_native_fork_source_bundle")
        carrier = conn.execute(
            "SELECT 1 FROM native_chat_asset_claims WHERE client_id = ? AND conversation_id = ? "
            "UNION ALL SELECT 1 FROM native_chat_asset_references WHERE client_id = ? AND conversation_id = ? LIMIT 1",
            (owner.client_id, request.source_conversation_id, owner.client_id, request.source_conversation_id),
        ).fetchone()
        if not allow_rich_fork and (carrier is not None or any(item.get("images") or item.get("assets") for item in rows)):
            raise NativeForkStoreError("unsupported_native_fork_assets")
        effective_assets = _embedded_asset_manifest(rows) if allow_rich_fork else ()
        if allow_rich_fork and request.asset_manifest and not effective_assets:
            effective_assets = request.asset_manifest
        projected = project_native_fork_context(state, rows, effective_assets)
        if not allow_rich_fork and projected.binding is not None:
            raise NativeForkStoreError("unsupported_native_fork_character_binding")
        messages = project_native_fork_messages(rows, context=projected)
        if projected.retained_context_digest != request.retained_context_digest or [
            (item["id"], item["revision"]) for item in messages
        ] != [(member.id, member.revision) for member in selection.messages]:
            raise NativeForkStoreError("stale_retained_source")
        child_id = self._db.ctx.new_uuid()
        message_map = {item["id"]: self._db.ctx.new_uuid() for item in messages}
        call_map = {call["id"]: self._db.ctx.new_uuid() for item in messages for call in item["tool_calls"]}
        fork_root_id = (
            (source["root_id"] or request.source_conversation_id)
            if allow_rich_fork
            else child_id
        )
        forked_from_message_id = (
            messages[-1]["id"] if (allow_rich_fork and messages) else None
        )
        conv_payload: dict[str, Any] = {
            "id": child_id,
            "root_id": fork_root_id,
            "title": request.child_title,
            "character_id": None,
            "client_id": owner.client_id,
            "scope_type": owner.scope.kind,
            "workspace_id": owner.scope.workspace_id,
        }
        if allow_rich_fork:
            conv_payload["parent_conversation_id"] = request.source_conversation_id
            if forked_from_message_id is not None:
                conv_payload["forked_from_message_id"] = forked_from_message_id
        if self._db.add_conversation(conv_payload, conn=conn) != child_id:
            raise NativeForkStoreError("child_write_failed")
        self._write_fork_messages(
            owner,
            request,
            child_id,
            messages,
            message_map,
            call_map,
            allow_rich_fork=allow_rich_fork,
            wire_json=_wire_json,
            conn=conn,
        )
        return self._finalize_fork_child(
            owner,
            request,
            attempt,
            child_id,
            fork_root_id,
            forked_from_message_id,
            projected,
            effective_assets,
            message_map,
            operation_row=row,
            canonical_request=canonical,
            allow_rich_fork=allow_rich_fork,
            temporary=temporary,
            conn=conn,
        )

    def promote_temporary_fork(
        self,
        owner: Any,
        conversation_id: str,
        *,
        title: str | None = None,
        conn: Any,
    ) -> dict[str, Any]:
        """Explicitly promote a temporary forked branch into an independent durable root."""
        self._require_active_transaction(conn)
        if owner.client_id != self._db.client_id:
            raise NativeForkStoreError("operation_owner_mismatch")
        row = conn.execute(
            "SELECT id, title, root_id, parent_conversation_id, forked_from_message_id, "
            "scope_type, workspace_id, native_creation_operation_kind, native_bundle_json, deleted "
            "FROM conversations WHERE id = ? AND client_id = ?",
            (conversation_id, owner.client_id),
        ).fetchone()
        if row is None or row["deleted"]:
            raise NativeForkStoreError("conversation_not_found")
        if row["scope_type"] != owner.scope.kind or row["workspace_id"] != owner.scope.workspace_id:
            raise NativeForkStoreError("operation_owner_mismatch")
        bundle: dict[str, Any] = {}
        if row["native_bundle_json"]:
            try:
                bundle = json.loads(row["native_bundle_json"])
            except (TypeError, ValueError):
                bundle = {}
        if row["native_creation_operation_kind"] != "native_fork_v1" or bundle.get("temporary") is not True:
            raise NativeForkStoreError("not_temporary_fork")
        bundle["temporary"] = False
        bundle["promoted_to_independent_root"] = True
        bundle["lineage"] = {
            "root_id": conversation_id,
            "parent_conversation_id": None,
            "forked_from_message_id": None,
            "promoted_from_parent_id": row["parent_conversation_id"],
        }
        new_title = title.strip() if isinstance(title, str) and title.strip() else row["title"]
        now_iso = self._db.ctx.utc_now_iso()
        conn.execute(
            "UPDATE conversations SET root_id = ?, parent_conversation_id = NULL, "
            "forked_from_message_id = NULL, title = ?, native_bundle_json = ?, "
            "version = COALESCE(version, 1) + 1, last_modified = ? "
            "WHERE id = ? AND client_id = ?",
            (
                conversation_id,
                new_title,
                json.dumps(bundle, sort_keys=True, separators=(",", ":")),
                now_iso,
                conversation_id,
                owner.client_id,
            ),
        )
        return {
            "conversation_id": conversation_id,
            "root_id": conversation_id,
            "title": new_title,
            "temporary": False,
            "promoted_to_independent_root": True,
        }

    def update_asset_context_flag(
        self,
        owner: Any,
        conversation_id: str,
        reference_id: str,
        *,
        context_enabled: bool,
        conn: Any,
    ) -> dict[str, Any]:
        """Toggle ``context_enabled`` on a retained asset reference owned by ``owner``."""
        self._require_active_transaction(conn)
        if owner.client_id != self._db.client_id:
            raise NativeForkStoreError("operation_owner_mismatch")
        conv = conn.execute(
            "SELECT scope_type, workspace_id, native_bundle_json, deleted "
            "FROM conversations WHERE id = ? AND client_id = ?",
            (conversation_id, owner.client_id),
        ).fetchone()
        if conv is None or conv["deleted"]:
            raise NativeForkStoreError("conversation_not_found")
        if conv["scope_type"] != owner.scope.kind or conv["workspace_id"] != owner.scope.workspace_id:
            raise NativeForkStoreError("operation_owner_mismatch")
        now_iso = self._db.ctx.utc_now_iso()
        existing_ref = conn.execute(
            "SELECT owner_key FROM native_chat_asset_references "
            "WHERE client_id = ? AND conversation_id = ? AND reference_id = ?",
            (owner.client_id, conversation_id, reference_id),
        ).fetchone()
        if existing_ref is not None and existing_ref["owner_key"] != owner.owner_key:
            raise NativeForkStoreError("asset_reference_not_found")
        updated = conn.execute(
            "UPDATE native_chat_asset_references SET context_enabled = ?, revision = revision + 1, updated_at = ? "
            "WHERE client_id = ? AND owner_key = ? AND conversation_id = ? AND reference_id = ?",
            (bool(context_enabled), now_iso, owner.client_id, owner.owner_key, conversation_id, reference_id),
        )
        bundle_updated = False
        if conv["native_bundle_json"]:
            try:
                bundle = json.loads(conv["native_bundle_json"])
            except (TypeError, ValueError):
                bundle = {}
            assets = bundle.get("retained_assets")
            if isinstance(assets, list):
                for entry in assets:
                    if isinstance(entry, dict) and entry.get("reference_id") == reference_id:
                        entry["context_enabled"] = bool(context_enabled)
                        bundle_updated = True
                if bundle_updated:
                    conn.execute(
                        "UPDATE conversations SET native_bundle_json = ?, last_modified = ? "
                        "WHERE id = ? AND client_id = ?",
                        (
                            json.dumps(bundle, sort_keys=True, separators=(",", ":")),
                            now_iso,
                            conversation_id,
                            owner.client_id,
                        ),
                    )
        if updated.rowcount == 0 and not bundle_updated:
            raise NativeForkStoreError("asset_reference_not_found")
        return {
            "conversation_id": conversation_id,
            "reference_id": reference_id,
            "context_enabled": bool(context_enabled),
        }

    def hard_purge_operation_bindings(
        self, client_id: str, conversation_id: str, *, conn: Any, lock: bool = False,
    ) -> tuple[tuple[str, str, str | None], ...]:
        """Find ordered operation identities and original namespaces for purge."""
        if client_id != self._db.client_id:
            raise NativeForkStoreError("operation_owner_mismatch")
        self._require_active_transaction(conn)
        suffix = " FOR UPDATE OF op" if lock and self._db.backend_type == BackendType.POSTGRESQL else ""
        rows = conn.execute(
            """
            SELECT op.operation_kind, op.operation_id, op.admission_namespace_id
            FROM native_chat_operations AS op
            WHERE op.client_id = ? AND (
                (op.child_conversation_id = ? AND op.state = 'committed')
                OR EXISTS (
                    SELECT 1 FROM conversations AS chat
                    WHERE chat.id = ? AND chat.client_id = op.client_id
                      AND chat.native_creation_operation_kind = op.operation_kind
                      AND chat.native_creation_operation_id = op.operation_id
                )
                OR EXISTS (
                    SELECT 1 FROM native_chat_asset_claims AS claim
                    JOIN native_chat_asset_candidates AS candidate
                      ON candidate.client_id = claim.client_id AND candidate.candidate_id = claim.candidate_id
                    WHERE claim.client_id = op.client_id AND claim.conversation_id = ? AND claim.state = 'live'
                      AND candidate.operation_kind = op.operation_kind
                      AND candidate.operation_id = op.operation_id
                )
            )
            ORDER BY op.operation_kind, op.operation_id
            """ + suffix,  # nosec B608 - fixed backend-only lock suffix.
            (client_id, conversation_id, conversation_id, conversation_id),
        ).fetchall()
        return tuple(
            (row["operation_kind"], row["operation_id"], row["admission_namespace_id"]) for row in rows
        )

    def mark_child_gone(self, client_id: str, child_id: str, *, conn: Any) -> None:
        """Burn a child's creation receipt before deleting the child row."""
        query = (
            "SELECT operation_kind, operation_id FROM native_chat_operations "
            "WHERE client_id = ? AND child_conversation_id = ? AND state = 'committed' "
            "ORDER BY operation_kind, operation_id FOR UPDATE"
            if self._db.backend_type == BackendType.POSTGRESQL
            else "SELECT operation_kind, operation_id FROM native_chat_operations "
            "WHERE client_id = ? AND child_conversation_id = ? AND state = 'committed' "
            "ORDER BY operation_kind, operation_id"
        )
        rows = conn.execute(
            query,
            (client_id, child_id),
        ).fetchall()
        for row in rows:
            conn.execute(
                "UPDATE native_chat_operations SET state = 'gone', result_json = NULL, "
                "terminal_reason = 'child_deleted', updated_at = ? "
                "WHERE client_id = ? AND operation_kind = ? AND operation_id = ?",
                (self._db.ctx.utc_now_iso(), client_id, row["operation_kind"], row["operation_id"]),
            )
