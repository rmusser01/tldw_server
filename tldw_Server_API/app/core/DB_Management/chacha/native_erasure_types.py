"""Immutable, content-free erasure and delivery authority."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Chat.native_fork_projection import AuthorizedNativeOwner
    from tldw_Server_API.app.core.Chat.native_fork_schemas import NativeAssetRetentionRequestV1
    from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import NativeQuotaOwner
    from tldw_Server_API.app.core.Storage.native_storage_authority import NativeStorageAuthority

PHASES = ("purge", "redact_local", "settle_assets", "redact_settled", "verify", "verified", "reopened")
BLOCK_CODES = (
    "native_erasure_incomplete",
    "native_authority_unavailable",
    "native_storage_identity_mismatch",
    "native_ownership_repair_required",
)


def _counter(value: Any, minimum: int = 0) -> None:
    if type(value) is not int or not minimum <= value <= 2**63 - 1:
        raise ValueError("invalid_native_erasure_counter")


def _identity(value: Any, *, opaque: bool = False) -> None:
    if (
        type(value) is not str
        or not value
        or len(value) > 256
        or (opaque and re.fullmatch(r"[0-9a-f]{32}", value) is None)
    ):
        raise ValueError("invalid_native_erasure_identity")


@dataclass(frozen=True)
class ChatErasureEpoch:
    """Retained proof for one original owner closure, across later closures."""

    client_id: str
    owner_namespace_id: str
    closed_epoch: int
    phase: str
    revision: int
    completion_id: str | None
    deleted_messages: int

    def __post_init__(self) -> None:
        _identity(self.client_id)
        _identity(self.owner_namespace_id, opaque=True)
        _counter(self.closed_epoch, 1)
        _counter(self.revision)
        _counter(self.deleted_messages)
        if self.phase not in PHASES or (self.completion_id is not None) != (self.phase in ("verified", "reopened")):
            raise ValueError("invalid_native_erasure_phase")
        if self.completion_id is not None:
            _identity(self.completion_id, opaque=True)


@dataclass(frozen=True)
class ChatCleanupWork:
    """Stable candidate-generation or epoch-phase delivery identity."""

    work_id: str
    client_id: str
    owner_namespace_id: str
    kind: str
    phase: str
    delivery_generation: int
    candidate_id: str | None
    attempt_generation: int | None
    closed_epoch: int | None
    state: str
    next_attempt_at: str | None
    blocker_code: str | None

    def __post_init__(self) -> None:
        for value in (self.work_id, self.client_id):
            _identity(value)
        _identity(self.owner_namespace_id, opaque=True)
        _counter(self.delivery_generation, 1)
        if self.kind == "epoch_phase":
            _counter(self.closed_epoch, 1)
            if self.candidate_id is not None or self.attempt_generation is not None or self.phase not in PHASES:
                raise ValueError("invalid_native_cleanup_identity")
        elif self.kind == "candidate_generation":
            _identity(self.candidate_id)
            _counter(self.attempt_generation, 1)
            if self.closed_epoch is not None or self.phase != "settle_assets":
                raise ValueError("invalid_native_cleanup_identity")
        else:
            raise ValueError("invalid_native_cleanup_identity")
        if (
            self.state not in ("pending", "verified", "blocked")
            or self.blocker_code not in (None, *BLOCK_CODES)
            or (self.state == "blocked") != (self.blocker_code is not None)
        ):
            raise ValueError("invalid_native_cleanup_state")
        if self.next_attempt_at is not None:
            _identity(self.next_attempt_at)


@dataclass(frozen=True)
class ErasedAssetIdentity:
    """Original physical and quota identity after content descriptors are removed."""

    client_id: str
    owner_namespace_id: str
    candidate_id: str
    attempt_generation: int
    quota_reservation_key: str
    user_pool_id: str
    pool_ids: tuple[str, ...]
    authority_id: str
    root_generation: str
    host_id: str
    namespace_id: str
    upload_id: str

    def __post_init__(self) -> None:
        _identity(self.owner_namespace_id, opaque=True)
        _counter(self.attempt_generation, 1)
        for name in (
            "client_id",
            "candidate_id",
            "quota_reservation_key",
            "user_pool_id",
            "authority_id",
            "root_generation",
            "host_id",
            "namespace_id",
            "upload_id",
        ):
            _identity(getattr(self, name))
        if type(self.pool_ids) is not tuple or not self.pool_ids or len(set(self.pool_ids)) != len(self.pool_ids):
            raise ValueError("invalid_native_erased_pool_identity")
        for value in self.pool_ids:
            _identity(value)


@dataclass(frozen=True)
class ErasedAssetReceipt:
    """Monotonic redaction acknowledgment without any content-derived metadata."""

    identity: ErasedAssetIdentity
    physical_erased: bool
    quota_erased: bool
    receipt_version: str = "native-erased-v1"

    def __post_init__(self) -> None:
        if (
            not isinstance(self.identity, ErasedAssetIdentity)
            or type(self.physical_erased) is not bool
            or type(self.quota_erased) is not bool
            or self.receipt_version != "native-erased-v1"
        ):
            raise ValueError("invalid_native_erased_receipt")


@dataclass(frozen=True)
class NativeAssetSettlementSource:
    """Verified original candidate facts detached from the owning transaction."""

    identity: ErasedAssetIdentity
    receipt: ErasedAssetReceipt | None
    transfer: dict[str, Any] | None
    authority: NativeStorageAuthority | None
    quota_owner: NativeQuotaOwner | None


@dataclass(frozen=True)
class ChatErasureCandidate:
    """Original inputs for internal adapter execution, never a delivery payload."""

    candidate_id: str
    attempt_generation: int
    state: str
    owner: AuthorizedNativeOwner
    operation_kind: str
    operation_id: str
    request_digest: str
    request: NativeAssetRetentionRequestV1
    quota_owner: NativeQuotaOwner
    host_id: str
