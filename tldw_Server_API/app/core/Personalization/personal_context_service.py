"""Authenticated service boundary for the server Personal Context profile."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from loguru import logger
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from tldw_profile_core import (
    ActorType,
    AgentVisibility,
    ProfileControls,
    ProfileManifest,
    ProfilePayload,
    ProfileProposal,
    ProfileProvenance,
    ProfileRecord,
    ProfileScope,
    ProposalOperation,
    ProposalState,
    ProvenanceSource,
    RecordKind,
    RecordState,
    ScopeKind,
    SemanticKey,
    SyncMode,
)

from tldw_Server_API.app.core.DB_Management.Personal_Context_Repository import (
    _DIRECT_CONFIRMED_FULL_PROFILE_PURGE,
    DirectPurgeCleanupIntent,
    PurgeRequestIdentity,
    PurgeRequestReceipt,
    SignedPurgeBarrierState,
)
from tldw_Server_API.app.core.exceptions import (
    PersonalContextError,
    ProfileConflictError,
    ProfileKeyCollisionError,
    ProfileNotFoundError,
    ProfileUnsupportedOperationError,
)
from tldw_Server_API.app.core.Personalization.personal_context_export import (
    PLAINTEXT_EXPORT_CONFIRMATION,
    RECOVERY_EXPORT_CONFIRMATION,
    encrypt_recovery_export,
    require_confirmation,
)
from tldw_Server_API.app.core.Personalization.personal_context_publication import (
    CanonicalApplyReceipt,
    IngressIdentity,
)
from tldw_Server_API.app.core.Personalization.personal_context_repository import (
    PersonalContextRepository,
)
from tldw_Server_API.app.core.Personalization.personal_context_repository_models import (
    ConcurrentProfileUpdateError,
    ProfileAlreadyExistsError,
    ProfileIntegrityError,
    ProfileSemanticKeyCollisionError,
    ProfileStorageLockedError,
    ProfileUnsupportedSchemaError,
)
from tldw_Server_API.app.core.Personalization.personal_context_runtime_policy import (
    PROFILE_RUNTIME_POLICY_ID,
    RuntimePolicyVersion,
    ServerRuntimePolicy,
    WorkspaceRuntimePolicy,
)

_PayloadAdapter = TypeAdapter(ProfilePayload)
_ControlsAdapter = TypeAdapter(ProfileControls)
_SemanticKeyAdapter = TypeAdapter(SemanticKey)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service


class ProfileOperationalState(StrEnum):
    """Stable server profile readiness states exposed to clients."""

    ABSENT = "absent"
    AVAILABLE = "available"
    DISABLED = "disabled"
    LOCKED = "locked"
    REVIEW_REQUIRED = "review_required"
    PURGE_PENDING = "purge_pending"
    UNSUPPORTED = "unsupported"


class ProfileStatus(BaseModel):
    """Content-free profile status suitable for authenticated API responses."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    state: ProfileOperationalState
    profile_id: str | None = None
    revision: int | None = None
    purge_generation: int | None = None


_UNSET = object()


@dataclass(frozen=True, slots=True)
class RecordMutation:
    """Fields a user-authorized record update may replace."""

    payload: Any = _UNSET
    semantic_key: Any = _UNSET
    controls: Any = _UNSET
    expires_at: Any = _UNSET
    no_expiry: Any = _UNSET


@dataclass(frozen=True, slots=True)
class PersonalContextSyncSnapshot:
    """One transactionally-read canonical snapshot authorized for Sync bootstrap."""

    manifest: ProfileManifest
    scopes: tuple[ProfileScope, ...]
    records: tuple[ProfileRecord, ...]
    proposals: tuple[ProfileProposal, ...]
    integrity_key_id: str
    integrity_key: bytes
    cursor: str
    materialized: bool = True


class PersonalContextService:
    """Own all authenticated Personal Context reads and mutations for one user."""

    def __init__(
        self,
        repository: PersonalContextRepository,
        *,
        clock: Callable[[], datetime] | None = None,
        id_factory: Callable[[str], str] | None = None,
        workspace_access: Callable[[str], bool] | None = None,
        after_commit_relay: Callable[[str], None] | None = None,
        after_commit_purge_cleanup: Callable[[DirectPurgeCleanupIntent], None]
        | None = None,
    ) -> None:
        self._repository = repository
        self._clock = clock or (lambda: datetime.now(UTC))
        self._id_factory = id_factory or (lambda label: f"{label}-{uuid.uuid4()}")
        self._workspace_access = workspace_access or (lambda _workspace_id: False)
        self._after_commit_relay = after_commit_relay
        self._after_commit_purge_cleanup = after_commit_purge_cleanup
        self._resume_signed_purge: Callable[[], bool] | None = None

    def set_after_commit_relay(self, callback: Callable[[str], None] | None) -> None:
        """Install the best-effort relay hook after authenticated wiring exists."""

        self._after_commit_relay = callback

    def set_after_commit_purge_cleanup(
        self,
        callback: Callable[[DirectPurgeCleanupIntent], None] | None,
    ) -> None:
        """Install the direct-purge-only cleanup worker after authenticated wiring."""

        self._after_commit_purge_cleanup = callback

    def set_signed_purge_resume(self, callback: Callable[[], bool] | None) -> None:
        """Install the Sync hook that finishes an already signed purge when it is allowed to."""

        self._resume_signed_purge = callback

    def _run_direct_purge_cleanup(
        self,
        *,
        profile_id: str | None = None,
        purge_generation: int | None = None,
    ) -> str:
        """Claim and execute only a previously minted direct-purge cleanup intent."""

        if self._after_commit_purge_cleanup is None:
            return "none"
        owner_token = self._id_factory("purge-cleanup-owner")
        intent = self._repository.claim_direct_purge_cleanup(
            owner_token=owner_token,
            profile_id=profile_id,
            purge_generation=purge_generation,
        )
        if intent is None:
            return "none"
        try:
            self._after_commit_purge_cleanup(intent)
            if not self._repository.checkpoint_direct_purge_storage():
                raise PersonalContextError("Personal Context retention checkpoint is incomplete")
            self._repository.complete_direct_purge_cleanup(intent)
        except Exception:  # noqa: BLE001 - cleanup debt remains durable and retryable.
            try:
                self._repository.release_direct_purge_cleanup(intent)
            except Exception:  # noqa: BLE001 - an expired owner fence remains recoverable.
                return "failed"
            return "failed"
        return "complete"

    def cleanup_sync_history(
        self,
        intent: DirectPurgeCleanupIntent,
        *,
        user_id: str,
        sync: SyncV2Service,
    ) -> None:
        """Verify and scrub every active or archived dataset bound to a purged profile.

        Args:
            intent: Live direct-purge intent claimed from this service's repository.
            user_id: Authenticated owner whose Sync datasets may be inspected.
            sync: Injected Sync service providing dataset storage and shredding.

        Raises:
            PermissionError: If the repository cannot authenticate the live intent.
            SyncStoreError: If the verified capability cannot authorize Sync cleanup.
            DatabaseError: If storage cleanup fails; its durable debt stays retryable.
        """

        for dataset in sync.store.list_datasets_for_user(user_id, include_archived=True):
            state = dataset.metadata.get("personal_context")
            if not isinstance(state, dict) or state.get("profile_id") != getattr(
                intent, "profile_id", None
            ):
                continue
            claim = self._repository.verify_direct_purge_cleanup_claim(
                intent,
                user_id=user_id,
                dataset_id=dataset.dataset_id,
                store=sync.store,
                database=sync.store.db,
            )
            sync.shred_authorized_personal_context_history(claim)

    def _relay_after_commit(self, profile_id: str) -> None:
        """Schedule recovery only after the canonical transaction committed."""

        if self._after_commit_relay is None:
            return
        try:
            self._after_commit_relay(profile_id)
        except Exception:  # noqa: BLE001 - post-commit delivery must be isolated.
            # Relay debt is durable; mutation success must never depend on egress.
            try:
                logger.opt(exception=False).warning(
                    "personal_context_after_commit_relay_failed: durable recovery pending"
                )
            except Exception:  # noqa: BLE001 - a failing log sink cannot undo a commit.
                return
            return

    def _now(self) -> datetime:
        value = self._clock()
        if value.tzinfo is None:
            raise ValueError("Personal Context clock must be timezone-aware")
        return value.replace(microsecond=(value.microsecond // 1_000) * 1_000)

    def _profile_id(self) -> str:
        profile_ids = self._repository.profile_ids()
        if not profile_ids:
            if self._repository.has_profile_state():
                raise ProfileStorageLockedError("Personal Context key material exists without a manifest")
            raise ProfileNotFoundError("Personal context profile not found")
        if len(profile_ids) != 1:
            raise ProfileIntegrityError("Multiple Personal Context manifests exist")
        return profile_ids[0]

    def _manifest(self) -> ProfileManifest:
        profile_id = self._profile_id()
        manifest = self._repository.get_manifest(profile_id)
        if manifest is None:
            raise ProfileIntegrityError("Personal Context manifest is unavailable")
        return manifest

    def _writable_manifest(self) -> ProfileManifest:
        """Return the manifest only while the profile accepts mutations."""

        manifest = self._manifest()
        if not self._repository.list_scopes(manifest.profile_id, limit=1):
            raise ProfileUnsupportedOperationError("profile_purge_pending")
        return manifest

    def _next_manifest(self, current: ProfileManifest) -> ProfileManifest:
        return ProfileManifest.model_validate(
            {
                **current.model_dump(mode="python"),
                "revision": current.revision + 1,
                "updated_at": self._now(),
                "current_version_id": self._id_factory("manifest-version"),
            }
        )

    def sync_integrity_key(self, profile_id: str) -> tuple[str, bytes]:
        """Resolve canonical integrity custody for this user's Sync dataset."""

        if profile_id != self._profile_id():
            raise ProfileNotFoundError("Personal context profile not found")
        return self._repository.sync_integrity_key(profile_id)

    @staticmethod
    def _sync_plan_id(profile_id: str, label: str) -> str:
        """Derive stable opaque object IDs from one random reserved profile ID."""

        value = uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"tldw:personal-context:sync-bootstrap:{profile_id}:{label}",
        )
        return f"{label}-{value}"

    @staticmethod
    def _sync_bootstrap_cursor(
        *,
        manifest: ProfileManifest,
        scopes: tuple[ProfileScope, ...],
        records: tuple[ProfileRecord, ...],
        proposals: tuple[ProfileProposal, ...],
        integrity_key_id: str,
    ) -> str:
        """Hash one exact canonical or planned bootstrap snapshot."""

        cursor_values = [
            f"manifest:{manifest.profile_id}:{manifest.current_version_id}",
            f"purge:{manifest.purge_generation}",
            f"integrity:{integrity_key_id}",
            *(f"scope:{item.scope_id}:{item.version_id}" for item in scopes),
            *(f"record:{item.record_id}:{item.version_id}" for item in records),
            *(
                "proposal:"
                + item.proposal_id
                + ":"
                + hashlib.sha256(item.model_dump_json().encode()).hexdigest()
                for item in proposals
            ),
        ]
        return "personal-context-bootstrap-v1:" + hashlib.sha256(
            "\x1e".join(sorted(cursor_values)).encode()
        ).hexdigest()

    def plan_sync_bootstrap(self) -> PersonalContextSyncSnapshot:
        """Return a stable snapshot without creating canonical content replicas."""

        if self._repository.profile_ids():
            return self.sync_bootstrap_snapshot()
        try:
            profile_id, created_at_text, key_id, key = (
                self._repository.reserve_sync_profile(self._id_factory("profile"))
            )
        except ProfileAlreadyExistsError:
            return self.sync_bootstrap_snapshot()
        try:
            created_at = datetime.fromisoformat(
                created_at_text.replace("Z", "+00:00")
            )
        except ValueError:
            raise ProfileIntegrityError(
                "profile key reservation timestamp is invalid"
            ) from None
        if created_at.tzinfo is None:
            raise ProfileIntegrityError("profile key reservation timestamp is invalid")
        manifest = ProfileManifest(
            profile_id=profile_id,
            revision=0,
            purge_generation=0,
            created_at=created_at,
            updated_at=created_at,
            current_version_id=self._sync_plan_id(profile_id, "manifest-version"),
        )
        global_scope = ProfileScope(
            scope_id=self._sync_plan_id(profile_id, "scope"),
            profile_id=profile_id,
            kind=ScopeKind.GLOBAL,
            version_id=self._sync_plan_id(profile_id, "scope-version"),
            created_at=created_at,
            updated_at=created_at,
        )
        scopes = (global_scope,)
        return PersonalContextSyncSnapshot(
            manifest=manifest,
            scopes=scopes,
            records=(),
            proposals=(),
            integrity_key_id=key_id,
            integrity_key=key,
            cursor=self._sync_bootstrap_cursor(
                manifest=manifest,
                scopes=scopes,
                records=(),
                proposals=(),
                integrity_key_id=key_id,
            ),
            materialized=False,
        )

    def materialize_sync_bootstrap(
        self,
        *,
        profile_id: str,
        bootstrap_cursor: str,
    ) -> PersonalContextSyncSnapshot:
        """Materialize exactly one reviewed bootstrap plan, idempotently."""

        planned = self.plan_sync_bootstrap()
        if (
            planned.manifest.profile_id != profile_id
            or planned.cursor != bootstrap_cursor
        ):
            raise ProfileConflictError("Personal context bootstrap plan changed")
        if not planned.materialized:
            if len(planned.scopes) != 1:
                raise ProfileIntegrityError("reviewed global scope is unavailable")
            try:
                self._repository.materialize_sync_profile(
                    planned.manifest,
                    planned.scopes[0],
                )
            except ConcurrentProfileUpdateError as exc:
                raise ProfileConflictError(
                    "Personal context bootstrap plan changed"
                ) from exc
        materialized = self.sync_bootstrap_snapshot()
        if materialized.cursor != bootstrap_cursor:
            raise ProfileConflictError("Personal context bootstrap plan changed")
        return materialized

    def sync_bootstrap_snapshot(self) -> PersonalContextSyncSnapshot:
        """Return all eligible canonical Sync heads from one repository read transaction."""

        profile_id = self._profile_id()
        manifest, scopes, records, proposals, key_id, key = self._repository.sync_bootstrap_snapshot(
            profile_id
        )
        records = tuple(
            record for record in records if record.controls.sync_mode is SyncMode.SYNCABLE
        )
        proposals = tuple(
            proposal
            for proposal in proposals
            if proposal.proposed_record is None
            or proposal.proposed_record.controls.sync_mode is SyncMode.SYNCABLE
        )
        return PersonalContextSyncSnapshot(
            manifest=manifest,
            scopes=scopes,
            records=records,
            proposals=proposals,
            integrity_key_id=key_id,
            integrity_key=key,
            cursor=self._sync_bootstrap_cursor(
                manifest=manifest,
                scopes=scopes,
                records=records,
                proposals=proposals,
                integrity_key_id=key_id,
            ),
        )

    def sync_encryption_key(self, profile_id: str) -> tuple[bytes, int]:
        """Resolve canonical encryption custody for this user's Sync dataset."""

        if profile_id != self._profile_id():
            raise ProfileNotFoundError("Personal context profile not found")
        return self._repository.sync_encryption_key(profile_id)

    def status(self) -> ProfileStatus:
        """Return a content-free operational state without leaking profile records."""

        try:
            profile_ids = self._repository.profile_ids()
            if not profile_ids:
                state = (
                    ProfileOperationalState.LOCKED
                    if self._repository.has_profile_state()
                    and not self._repository.has_sync_profile_reservation()
                    else ProfileOperationalState.ABSENT
                )
                return ProfileStatus(state=state)
            if len(profile_ids) != 1:
                return ProfileStatus(state=ProfileOperationalState.LOCKED)
            profile_id = profile_ids[0]
            manifest = self._repository.get_manifest(profile_id)
            if manifest is None:
                return ProfileStatus(state=ProfileOperationalState.LOCKED)
            base = {
                "profile_id": profile_id,
                "revision": manifest.revision,
                "purge_generation": manifest.purge_generation,
            }
            if not self._repository.list_scopes(profile_id):
                return ProfileStatus(
                    state=ProfileOperationalState.PURGE_PENDING,
                    **base,
                )
            now = self._now()
            if self._has_live_pending_proposal(profile_id, now=now):
                return ProfileStatus(
                    state=ProfileOperationalState.REVIEW_REQUIRED,
                    **base,
                )
            if not self.get_runtime_policy().enabled:
                return ProfileStatus(state=ProfileOperationalState.DISABLED, **base)
            return ProfileStatus(state=ProfileOperationalState.AVAILABLE, **base)
        except ProfileUnsupportedSchemaError:
            return ProfileStatus(state=ProfileOperationalState.UNSUPPORTED)
        except (ProfileIntegrityError, ProfileStorageLockedError, ValidationError):
            return ProfileStatus(state=ProfileOperationalState.LOCKED)

    def create_profile(self, *, runtime_enabled: bool = False) -> ProfileManifest:
        """Create one empty canonical profile and its required global scope."""

        if self._repository.has_sync_profile_reservation():
            planned = self.plan_sync_bootstrap()
            if planned.materialized or len(planned.scopes) != 1:
                raise ProfileConflictError("Personal context profile already exists")
            runtime_policy = (
                ServerRuntimePolicy(enabled=True).model_dump(mode="json")
                if runtime_enabled
                else None
            )
            runtime_version_id = (
                self._id_factory("runtime-version") if runtime_enabled else None
            )
            try:
                self._repository.materialize_sync_profile(
                    planned.manifest,
                    planned.scopes[0],
                    runtime_policy=runtime_policy,
                    runtime_version_id=runtime_version_id,
                )
            except (ConcurrentProfileUpdateError, ProfileAlreadyExistsError) as exc:
                raise ProfileConflictError(
                    "Personal context profile already exists"
                ) from exc
            self._relay_after_commit(planned.manifest.profile_id)
            return planned.manifest

        now = self._now()
        profile_id = self._id_factory("profile")
        manifest = ProfileManifest(
            profile_id=profile_id,
            revision=0,
            purge_generation=0,
            created_at=now,
            updated_at=now,
            current_version_id=self._id_factory("manifest-version"),
        )
        global_scope = ProfileScope(
            scope_id=self._id_factory("scope"),
            profile_id=profile_id,
            kind=ScopeKind.GLOBAL,
            version_id=self._id_factory("scope-version"),
            created_at=now,
            updated_at=now,
        )
        runtime_policy = ServerRuntimePolicy(enabled=True).model_dump(mode="json") if runtime_enabled else None
        runtime_version_id = self._id_factory("runtime-version") if runtime_enabled else None
        try:
            self._repository.create_profile(
                manifest,
                global_scope,
                runtime_policy=runtime_policy,
                runtime_version_id=runtime_version_id,
            )
        except ProfileAlreadyExistsError as exc:
            raise ProfileConflictError("Personal context profile already exists") from exc
        self._relay_after_commit(manifest.profile_id)
        return manifest

    def apply_sync_object(
        self,
        *,
        domain: str,
        value: ProfileManifest | ProfileScope | ProfileRecord | ProfileProposal | Mapping[str, Any],
        actor_type: str,
        actor_id: str | None,
        base_object_hash: str | None = None,
    ) -> ProfileManifest | ProfileScope | ProfileRecord | ProfileProposal | Mapping[str, Any]:
        """Apply one adapter-authenticated canonical Sync object exactly once.

        Sync adapters own transport integrity and lineage hashes. This service
        remains the only mutation boundary and re-checks canonical profile,
        scope, record-version, proposal, and purge fences in repository
        transactions.
        """

        del base_object_hash
        if actor_type != "sync" or not isinstance(actor_id, str) or not actor_id:
            raise PermissionError("Personal Context sync actor is invalid")
        try:
            if domain == "personal_context.manifest":
                manifest = ProfileManifest.model_validate(value)
                current = self._manifest()
                if manifest == current:
                    return current
                if manifest.profile_id != current.profile_id:
                    raise ProfileConflictError("Personal context profile changed")
                self._repository.commit_manifest_version(
                    manifest,
                    expected_version_id=current.current_version_id,
                )
                return manifest

            profile_id = self._profile_id()
            if domain == "personal_context.scope":
                scope = ProfileScope.model_validate(value)
                if scope.profile_id != profile_id:
                    raise ProfileConflictError("Personal context profile changed")
                current_scope = self._repository.get_scope(profile_id, scope.scope_id)
                if scope == current_scope:
                    return scope
                if current_scope is not None and (
                    scope.kind is not current_scope.kind
                    or scope.created_at != current_scope.created_at
                    or scope.updated_at < current_scope.updated_at
                    or scope.version_id == current_scope.version_id
                ):
                    raise ProfileConflictError("Personal context scope changed")
                if (
                    current_scope is None
                    and scope.kind is ScopeKind.GLOBAL
                    and any(
                        candidate.kind is ScopeKind.GLOBAL
                        for candidate in self.list_scopes()
                    )
                ):
                    raise ProfileConflictError("Personal context global scope changed")
                self._repository.commit_scope(
                    scope,
                    expected_version_id=(
                        None if current_scope is None else current_scope.version_id
                    ),
                )
                return scope

            if domain == "personal_context.record":
                record = ProfileRecord.model_validate(value)
                if record.profile_id != profile_id:
                    raise ProfileConflictError("Personal context profile changed")
                self._require_scope(profile_id, record.scope_id)
                self._validate_server_controls(record.controls)
                current_record = self._repository.get_record(profile_id, record.record_id)
                if record == current_record:
                    return record
                expected_version = (
                    None if current_record is None else current_record.version_id
                )
                orphan_tombstone = (
                    current_record is None
                    and record.state is RecordState.DELETED
                    and record.payload is None
                    and record.parent_version_id is not None
                )
                if record.parent_version_id != expected_version and not orphan_tombstone:
                    raise ProfileConflictError("Personal context record changed")
                if current_record is not None and (
                    current_record.state is RecordState.DELETED
                    or record.scope_id != current_record.scope_id
                    or record.kind is not current_record.kind
                    or record.created_at != current_record.created_at
                    or record.updated_at < current_record.updated_at
                    or record.version_id == current_record.version_id
                ):
                    raise ProfileConflictError("Personal context record changed")
                self._ensure_semantic_key_available(
                    record,
                    excluding_record_id=(
                        None if current_record is None else current_record.record_id
                    ),
                )
                self._repository.commit_record_version(
                    record,
                    expected_version_id=expected_version,
                    allow_orphan_tombstone=orphan_tombstone,
                )
                return record

            if domain == "personal_context.proposal":
                proposal = ProfileProposal.model_validate(value)
                if proposal.profile_id != profile_id:
                    raise ProfileConflictError("Personal context profile changed")
                if (
                    proposal.state is ProposalState.PENDING
                    and proposal.proposed_record is not None
                    and proposal.proposed_record.controls.sync_mode
                    is SyncMode.DEVICE_ONLY
                ):
                    raise ValueError("Device-only proposals cannot synchronize")
                self._require_scope(profile_id, proposal.scope_id)
                current_proposal = self._repository.get_proposal(
                    profile_id, proposal.proposal_id
                )
                if proposal == current_proposal:
                    return proposal
                if proposal.state is ProposalState.PENDING:
                    if current_proposal is not None:
                        raise ProfileConflictError(
                            "Personal context proposal changed"
                        )
                    self.create_proposal(proposal)
                    return proposal
                if (
                    current_proposal is not None
                    and current_proposal.state is not ProposalState.PENDING
                ):
                    raise ProfileConflictError("Personal context proposal changed")
                self._repository.commit_synced_proposal_receipt(
                    proposal,
                    expected_manifest_version=self._manifest().current_version_id,
                )
                return proposal

            if domain == "personal_context.purge":
                barrier = dict(value)
                if set(barrier) != {
                    "schema_version",
                    "profile_id",
                    "purge_generation",
                }:
                    raise ValueError("Personal context purge barrier is invalid")
                current = self._manifest()
                if barrier["profile_id"] != current.profile_id:
                    raise ProfileConflictError("Personal context profile changed")
                generation = barrier["purge_generation"]
                if generation == current.purge_generation:
                    return barrier
                if generation != current.purge_generation + 1:
                    raise ProfileConflictError("Personal context purge generation changed")
                purged = ProfileManifest.model_validate(
                    {
                        **current.model_dump(mode="python"),
                        "revision": current.revision + 1,
                        "purge_generation": generation,
                        "updated_at": self._now(),
                        "current_version_id": self._id_factory("manifest-version"),
                    }
                )
                self._repository.purge_profile(
                    purged,
                    expected_manifest_version=current.current_version_id,
                )
                return barrier
        except (ConcurrentProfileUpdateError, ProfileSemanticKeyCollisionError) as exc:
            raise ProfileConflictError("Personal context changed concurrently") from exc
        raise ValueError("Unsupported Personal Context Sync domain")

    def apply_sync_ingress(
        self,
        *,
        identity: IngressIdentity,
        domain: str,
        value: ProfileManifest | ProfileScope | ProfileRecord | ProfileProposal | Mapping[str, Any],
        base_object_hash: str | None,
    ) -> CanonicalApplyReceipt:
        """Materialize one authenticated client envelope with replay-safe receipt."""

        try:
            receipt = self._repository.apply_ingress_and_publish(
                identity=identity,
                domain=domain,
                value=value,
                base_object_hash=base_object_hash,
            )
            self._relay_after_commit(self._profile_id())
            return receipt
        except (ConcurrentProfileUpdateError, ProfileSemanticKeyCollisionError) as exc:
            raise ProfileConflictError("Personal context changed concurrently") from exc

    def capture_sync_conflict(self, **identity: Any) -> dict[str, Any]:
        """Capture private canonical candidates and freezes for authenticated Sync ingress."""
        return self._repository.capture_sync_conflict(profile_id=self._profile_id(), **identity)

    def get_sync_conflict(self, conflict_id: str) -> dict[str, Any]:
        """Load a private conflict journal within this authenticated user's profile."""
        return self._repository.get_sync_conflict(self._profile_id(), conflict_id)

    def sync_conflict_staging_guard(self, conflict_id: str, **identity: Any) -> Any:
        """Hold this user's canonical authority through local candidate attachment."""
        return self._repository.sync_conflict_staging_guard(self._profile_id(), conflict_id, **identity)

    def resolve_sync_conflict(self, *, defer_relay: bool = False, **command: Any) -> dict[str, Any]:
        """Apply a reviewed exact choice through the canonical mutation authority."""
        try:
            profile_id = self._profile_id()
            receipt = self._repository.resolve_sync_conflict(profile_id=profile_id, **command)
            if not defer_relay and receipt.get("publication_batch_id") is not None:
                self._relay_after_commit(profile_id)
            return receipt
        except (ConcurrentProfileUpdateError, ProfileSemanticKeyCollisionError) as exc:
            raise ProfileConflictError("Personal Context conflict review changed") from exc

    def get_manifest(self) -> ProfileManifest:
        """Return the authenticated user's manifest."""

        return self._manifest()

    def list_scopes(self) -> tuple[ProfileScope, ...]:
        """Return canonical global and workspace scopes."""

        return self._repository.list_scopes(self._profile_id())

    def create_workspace_scope(self, workspace_id: str, label: str) -> ProfileScope:
        """Create a canonical scope only after workspace ownership is proven."""

        if not self._workspace_access(workspace_id):
            raise KeyError("Workspace not found")
        manifest = self._writable_manifest()
        now = self._now()
        scope = ProfileScope(
            scope_id=self._id_factory("scope"),
            profile_id=manifest.profile_id,
            kind=ScopeKind.WORKSPACE,
            version_id=self._id_factory("scope-version"),
            created_at=now,
            updated_at=now,
        )
        next_manifest = self._next_manifest(manifest)
        policy = WorkspaceRuntimePolicy(workspace_id=workspace_id, label=label)
        try:
            self._repository.commit_scope_and_manifest(
                scope,
                next_manifest,
                expected_scope_version=None,
                expected_manifest_version=manifest.current_version_id,
                runtime_policy=policy.model_dump(mode="json"),
                runtime_version_id=self._id_factory("runtime-version"),
            )
        except ConcurrentProfileUpdateError as exc:
            raise ProfileConflictError("Personal context profile changed") from exc
        self._relay_after_commit(manifest.profile_id)
        return scope

    def workspace_id_for_scope(self, scope_id: str) -> str:
        """Return an owned workspace ID from its encrypted local mapping."""

        value = self._repository.get_runtime_policy(self._profile_id(), scope_id)
        if value is None:
            raise KeyError("Workspace scope not found")
        _version_id, payload = value
        try:
            policy = WorkspaceRuntimePolicy.model_validate(payload)
        except ValidationError:
            raise ProfileIntegrityError("Runtime policy validation failed") from None
        if not self._workspace_access(policy.workspace_id):
            raise KeyError("Workspace not found")
        return policy.workspace_id

    def _require_scope(self, profile_id: str, scope_id: str) -> ProfileScope:
        scope = self._repository.get_scope(profile_id, scope_id)
        if scope is None:
            raise KeyError("Personal context scope not found")
        return scope

    @staticmethod
    def _validate_server_controls(controls: ProfileControls) -> None:
        if controls.sync_mode is SyncMode.DEVICE_ONLY:
            raise ProfileUnsupportedOperationError("server_device_only_unsupported")

    def build_manual_record(
        self,
        *,
        scope_id: str,
        payload: ProfilePayload | Mapping[str, Any],
        semantic_key: SemanticKey | Mapping[str, Any] | None,
        controls: ProfileControls | Mapping[str, Any],
        expires_at: datetime | None = None,
        no_expiry: bool = False,
    ) -> ProfileRecord:
        """Build, but do not persist, one validated manual active record."""

        manifest = self._writable_manifest()
        profile_id = manifest.profile_id
        self._require_scope(profile_id, scope_id)
        parsed_payload = _PayloadAdapter.validate_python(payload)
        parsed_controls = _ControlsAdapter.validate_python(controls)
        parsed_semantic_key = None if semantic_key is None else _SemanticKeyAdapter.validate_python(semantic_key)
        self._validate_server_controls(parsed_controls)
        now = self._now()
        return ProfileRecord(
            profile_id=profile_id,
            record_id=self._id_factory("record"),
            scope_id=scope_id,
            kind=RecordKind(parsed_payload.kind),
            payload=parsed_payload,
            semantic_key=parsed_semantic_key,
            state=RecordState.ACTIVE,
            controls=parsed_controls,
            provenance=ProfileProvenance(
                source=ProvenanceSource.MANUAL,
                actor=ActorType.USER,
                reason_code="manual_edit",
            ),
            version_id=self._id_factory("record-version"),
            parent_version_id=None,
            created_at=now,
            updated_at=now,
            expires_at=expires_at,
            no_expiry=no_expiry,
        )

    def _is_expired(self, record: ProfileRecord) -> bool:
        return record.expires_at is not None and record.expires_at <= self._now()

    def _ensure_semantic_key_available(
        self,
        record: ProfileRecord,
        *,
        excluding_record_id: str | None = None,
    ) -> None:
        if record.semantic_key is None or record.state is not RecordState.ACTIVE:
            return
        for existing in self._repository.list_records(record.profile_id):
            if (
                existing.record_id != excluding_record_id
                and existing.scope_id == record.scope_id
                and existing.kind is record.kind
                and existing.semantic_key == record.semantic_key
                and existing.state is RecordState.ACTIVE
                and not self._is_expired(existing)
            ):
                raise ProfileKeyCollisionError("Active semantic key already exists")

    def create_record(self, record: ProfileRecord) -> ProfileRecord:
        """Persist one already validated record through the mutation fence."""

        manifest = self._writable_manifest()
        if record.profile_id != manifest.profile_id:
            raise KeyError("Personal context profile not found")
        self._require_scope(manifest.profile_id, record.scope_id)
        self._validate_server_controls(record.controls)
        self._ensure_semantic_key_available(record)
        next_manifest = self._next_manifest(manifest)
        try:
            self._repository.commit_record_and_manifest(
                record,
                next_manifest,
                expected_record_version=None,
                expected_manifest_version=manifest.current_version_id,
            )
        except ProfileSemanticKeyCollisionError as exc:
            raise ProfileKeyCollisionError("Active semantic key already exists") from exc
        except ConcurrentProfileUpdateError as exc:
            raise ProfileConflictError("Personal context profile changed") from exc
        self._relay_after_commit(manifest.profile_id)
        return record

    def create_manual_record(self, **values: Any) -> ProfileRecord:
        """Build and persist one manual active record."""

        return self.create_record(self.build_manual_record(**values))

    def get_record(self, record_id: str) -> ProfileRecord:
        """Return one exact-user canonical record or a uniform not-found error."""

        record = self._repository.get_record(self._profile_id(), record_id)
        if record is None or record.state is RecordState.DELETED:
            raise KeyError("Personal context record not found")
        return record

    def list_records(self, *, include_archived: bool = False) -> tuple[ProfileRecord, ...]:
        """Return readable records, excluding tombstones and expired content."""

        records = self._repository.list_records(self._profile_id())
        return tuple(
            record
            for record in records
            if record.state is not RecordState.DELETED
            and not self._is_expired(record)
            and (include_archived or record.state is RecordState.ACTIVE)
        )

    def search_records(self, query: str, *, limit: int = 5) -> tuple[ProfileRecord, ...]:
        """Search a bounded user-owned projection without indexing plaintext."""

        if not 1 <= limit <= 20:
            raise ValueError("search limit must be between 1 and 20")
        needle = query.casefold().strip()
        if not needle:
            raise ValueError("search query must not be blank")
        matches = []
        for record in self.list_records():
            haystack = json.dumps(
                record.payload.model_dump(mode="json"),
                ensure_ascii=False,
                sort_keys=True,
            ).casefold()
            if needle in haystack:
                matches.append(record)
                if len(matches) == limit:
                    break
        return tuple(matches)

    def build_agent_visible_snapshot(
        self,
        *,
        workspace_id: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Build a bounded, version-fenced snapshot of agent-visible records (X07)."""

        if not 1 <= limit <= 50:
            raise ValueError("snapshot limit must be between 1 and 50")

        status_info = self.status()
        state = status_info.state
        if state in {
            ProfileOperationalState.ABSENT,
            ProfileOperationalState.LOCKED,
            ProfileOperationalState.PURGE_PENDING,
        }:
            return {
                "state": state.value,
                "runtime_enabled": False,
                "runtime_policy_version": None,
                "manifest_version": None,
                "snapshot_version": "",
                "workspace_id": workspace_id,
                "pending_proposal_count": 0,
                "excluded_counts": {
                    "user_only": 0,
                    "expired": 0,
                    "inactive_or_deleted": 0,
                    "other_scope": 0,
                    "runtime_disabled": 0,
                },
                "items": (),
            }

        profile_id = self._profile_id()
        manifest = self._repository.get_manifest(profile_id)
        manifest_version = manifest.current_version_id if manifest is not None else None
        runtime = self.get_runtime_policy()
        scopes = self.list_scopes()

        eligible_scope_ids: set[str] = set()
        for scope in scopes:
            if scope.kind is not ScopeKind.WORKSPACE or (
                workspace_id and getattr(scope, "workspace_id", None) == workspace_id
            ):
                eligible_scope_ids.add(scope.scope_id)

        excluded_counts = {
            "user_only": 0,
            "expired": 0,
            "inactive_or_deleted": 0,
            "other_scope": 0,
            "runtime_disabled": 0,
        }
        visible: list[ProfileRecord] = []
        for record in self._repository.list_records(profile_id):
            if record.state is not RecordState.ACTIVE:
                excluded_counts["inactive_or_deleted"] += 1
                continue
            if self._is_expired(record):
                excluded_counts["expired"] += 1
                continue
            if record.scope_id not in eligible_scope_ids:
                excluded_counts["other_scope"] += 1
                continue
            if record.controls.agent_visibility is not AgentVisibility.AGENT_VISIBLE:
                excluded_counts["user_only"] += 1
                continue
            if not runtime.enabled:
                excluded_counts["runtime_disabled"] += 1
                continue
            visible.append(record)

        bounded_items = tuple(visible[:limit])
        digest_input = json.dumps(
            {
                "manifest_version": manifest_version,
                "runtime_policy_version": runtime.version_id,
                "runtime_enabled": runtime.enabled,
                "workspace_id": workspace_id,
                "record_versions": sorted(r.version_id for r in bounded_items),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        snapshot_version = hashlib.sha256(digest_input).hexdigest()[:24]
        pending_proposals = self.list_proposals(pending_only=True, limit=200, offset=0)

        return {
            "state": state.value,
            "runtime_enabled": runtime.enabled,
            "runtime_policy_version": runtime.version_id,
            "manifest_version": manifest_version,
            "snapshot_version": snapshot_version,
            "workspace_id": workspace_id,
            "pending_proposal_count": len(pending_proposals),
            "excluded_counts": excluded_counts,
            "items": bounded_items,
        }

    def _replacement_record(
        self,
        current: ProfileRecord,
        mutation: RecordMutation,
        *,
        state: RecordState | None = None,
    ) -> ProfileRecord:
        payload = current.payload if mutation.payload is _UNSET else _PayloadAdapter.validate_python(mutation.payload)
        if payload is not None and RecordKind(payload.kind) is not current.kind:
            raise ValueError("record kind is immutable")
        semantic_key = (
            current.semantic_key
            if mutation.semantic_key is _UNSET
            else (None if mutation.semantic_key is None else _SemanticKeyAdapter.validate_python(mutation.semantic_key))
        )
        controls = (
            current.controls if mutation.controls is _UNSET else _ControlsAdapter.validate_python(mutation.controls)
        )
        self._validate_server_controls(controls)
        expires_at = current.expires_at if mutation.expires_at is _UNSET else mutation.expires_at
        no_expiry = current.no_expiry if mutation.no_expiry is _UNSET else mutation.no_expiry
        target_state = state or current.state
        if target_state is RecordState.DELETED:
            payload = None
            semantic_key = None
            expires_at = None
            no_expiry = False
        kind = current.kind if payload is None else RecordKind(payload.kind)
        return ProfileRecord.model_validate(
            {
                **current.model_dump(mode="python"),
                "kind": kind,
                "payload": payload,
                "semantic_key": semantic_key,
                "state": target_state,
                "controls": controls,
                "provenance": ProfileProvenance(
                    source=ProvenanceSource.MANUAL,
                    actor=ActorType.USER,
                    reason_code="manual_edit",
                    derived_from_record_id=current.record_id,
                ),
                "version_id": self._id_factory("record-version"),
                "parent_version_id": current.version_id,
                "updated_at": self._now(),
                "expires_at": expires_at,
                "no_expiry": no_expiry,
            }
        )

    def _commit_replacement(
        self,
        current: ProfileRecord,
        replacement: ProfileRecord,
        *,
        expected_version_id: str,
    ) -> ProfileRecord:
        if current.version_id != expected_version_id:
            raise ProfileConflictError("Personal context record changed")
        manifest = self._writable_manifest()
        self._ensure_semantic_key_available(
            replacement,
            excluding_record_id=current.record_id,
        )
        try:
            self._repository.commit_record_and_manifest(
                replacement,
                self._next_manifest(manifest),
                expected_record_version=expected_version_id,
                expected_manifest_version=manifest.current_version_id,
            )
        except ProfileSemanticKeyCollisionError as exc:
            raise ProfileKeyCollisionError("Active semantic key already exists") from exc
        except ConcurrentProfileUpdateError as exc:
            raise ProfileConflictError("Personal context record changed") from exc
        self._relay_after_commit(manifest.profile_id)
        return replacement

    def update_record(
        self,
        record_id: str,
        mutation: RecordMutation,
        *,
        expected_version_id: str,
    ) -> ProfileRecord:
        """Update one record with optimistic concurrency."""

        self._writable_manifest()
        current = self.get_record(record_id)
        if current.state is not RecordState.ACTIVE:
            raise ValueError("only active records can be updated")
        replacement = self._replacement_record(current, mutation)
        return self._commit_replacement(
            current,
            replacement,
            expected_version_id=expected_version_id,
        )

    def archive_record(self, record_id: str, *, expected_version_id: str) -> ProfileRecord:
        """Archive one active record."""

        self._writable_manifest()
        current = self.get_record(record_id)
        if current.state is not RecordState.ACTIVE:
            raise ValueError("only active records can be archived")
        replacement = self._replacement_record(
            current,
            RecordMutation(),
            state=RecordState.ARCHIVED,
        )
        return self._commit_replacement(
            current,
            replacement,
            expected_version_id=expected_version_id,
        )

    def restore_record(self, record_id: str, *, expected_version_id: str) -> ProfileRecord:
        """Restore one archived record after semantic-key validation."""

        self._writable_manifest()
        current = self.get_record(record_id)
        if current.state is not RecordState.ARCHIVED:
            raise ValueError("only archived records can be restored")
        replacement = self._replacement_record(
            current,
            RecordMutation(),
            state=RecordState.ACTIVE,
        )
        return self._commit_replacement(
            current,
            replacement,
            expected_version_id=expected_version_id,
        )

    def delete_record(self, record_id: str, *, expected_version_id: str) -> ProfileRecord:
        """Replace one record with a content-free tombstone."""

        self._writable_manifest()
        current = self.get_record(record_id)
        replacement = self._replacement_record(
            current,
            RecordMutation(),
            state=RecordState.DELETED,
        )
        return self._commit_replacement(
            current,
            replacement,
            expected_version_id=expected_version_id,
        )

    def create_proposal(self, proposal: ProfileProposal) -> ProfileProposal:
        """Persist one validated pending agent proposal for later review."""

        manifest = self._writable_manifest()
        profile_id = manifest.profile_id
        self._current_proposals(profile_id)
        if proposal.profile_id != profile_id:
            raise KeyError("Personal context profile not found")
        self._require_scope(profile_id, proposal.scope_id)
        if proposal.expires_at <= self._now():
            raise ValueError("proposal has expired")
        if proposal.proposed_record is not None:
            self._validate_server_controls(proposal.proposed_record.controls)
        try:
            self._repository.commit_proposal(
                proposal,
                expected_manifest_version=manifest.current_version_id,
            )
        except ConcurrentProfileUpdateError as exc:
            raise ProfileConflictError("Personal context proposal changed") from exc
        self._relay_after_commit(profile_id)
        return proposal

    def _current_proposals(self, profile_id: str) -> tuple[ProfileProposal, ...]:
        proposals = self._repository.list_unresolved_proposals(profile_id)
        now = self._now()
        expired = tuple(
            proposal for proposal in proposals if proposal.state is ProposalState.PENDING and proposal.expires_at <= now
        )
        for proposal in expired:
            try:
                self._repository.resolve_proposal(
                    profile_id,
                    proposal.proposal_id,
                    ProposalState.EXPIRED,
                )
            except (ConcurrentProfileUpdateError, ValueError):
                continue
        return self._repository.list_unresolved_proposals(profile_id) if expired else proposals

    def _has_live_pending_proposal(
        self,
        profile_id: str,
        *,
        now: datetime,
    ) -> bool:
        """Check review status without mutating expired proposal heads."""

        return any(
            proposal.state is ProposalState.PENDING and proposal.expires_at > now
            for proposal in self._repository.list_unresolved_proposals(profile_id)
        )

    def list_proposals(
        self,
        *,
        pending_only: bool = True,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[ProfileProposal, ...]:
        """Return proposal heads, optionally including content-free receipts."""

        if not 1 <= limit <= 200 or not 0 <= offset <= 1_000:
            raise ValueError("proposal page is out of bounds")
        profile_id = self._profile_id()
        proposals = self._current_proposals(profile_id)
        if not pending_only:
            return self._repository.list_proposals(
                profile_id,
                limit=limit,
                offset=offset,
            )
        now = self._now()
        pending = tuple(
            proposal for proposal in proposals if proposal.state is ProposalState.PENDING and proposal.expires_at > now
        )
        return pending[offset : offset + limit]

    def review_proposal(
        self,
        proposal_id: str,
        *,
        action: str,
        edited_payload: ProfilePayload | None = None,
    ) -> tuple[ProfileProposal, ProfileRecord | None]:
        """Accept or reject a pending proposal (with optional user edits on accept) and shred its body."""

        manifest = self._writable_manifest()
        profile_id = manifest.profile_id
        proposal = self._repository.get_proposal(profile_id, proposal_id)
        if proposal is None:
            raise KeyError("Personal context proposal not found")
        if action not in {"accept", "reject"}:
            raise ValueError("proposal action must be accept or reject")
        if action == "reject" and edited_payload is not None:
            raise ValueError("edited payload is only allowed when accepting a proposal")
        if proposal.state is not ProposalState.PENDING:
            raise ValueError("only pending proposals may be reviewed")
        if proposal.expires_at <= self._now():
            self._repository.resolve_proposal(
                profile_id,
                proposal_id,
                ProposalState.EXPIRED,
            )
            raise ValueError("proposal has expired")
        if action == "reject":
            return self._repository.reject_proposal(profile_id, proposal_id), None
        current: ProfileRecord | None = None
        if proposal.operation is ProposalOperation.CREATE:
            record = proposal.proposed_record
            if record is None:
                raise ProfileIntegrityError("Create proposal content is unavailable")
        else:
            if proposal.target_record_id is None or proposal.base_version_id is None:
                raise ProfileIntegrityError("Proposal target is unavailable")
            current = self.get_record(proposal.target_record_id)
            if current.version_id != proposal.base_version_id:
                raise ProfileConflictError("Proposal target changed")
            if current.scope_id != proposal.scope_id:
                raise ProfileConflictError("Proposal target scope changed")
            if proposal.operation is ProposalOperation.UPDATE:
                if current.state is not RecordState.ACTIVE:
                    raise ProfileConflictError("Proposal target is not active")
                record = proposal.proposed_record
                if record is None:
                    raise ProfileIntegrityError("Update proposal content is unavailable")
                if record.scope_id != current.scope_id:
                    raise ProfileConflictError("Proposal cannot move its target")
                if record.kind is not current.kind:
                    raise ProfileConflictError("Proposal cannot change record kind")
                if record.created_at != current.created_at:
                    raise ProfileConflictError("Proposal cannot change record creation time")
                if record.updated_at < current.updated_at:
                    raise ProfileConflictError("Proposal record is older than its target")
                if record.controls != current.controls:
                    raise ProfileConflictError("Proposal cannot change user controls")
            elif proposal.operation is ProposalOperation.ARCHIVE:
                if edited_payload is not None:
                    raise ValueError("edited payload is not supported for archive proposals")
                if current.state is not RecordState.ACTIVE:
                    raise ProfileConflictError("Proposal target is not active")
                record = self._replacement_record(
                    current,
                    RecordMutation(),
                    state=RecordState.ARCHIVED,
                )
            else:
                raise ProfileUnsupportedOperationError("server_proposal_operation_unsupported")
        if edited_payload is not None:
            validated_payload = _PayloadAdapter.validate_python(edited_payload)
            if RecordKind(validated_payload.kind) is not record.kind:
                raise ValueError("edited proposal payload cannot change record kind")
            record = ProfileRecord.model_validate(
                {
                    **record.model_dump(mode="python"),
                    "payload": validated_payload,
                    "provenance": ProfileProvenance(
                        source=ProvenanceSource.MANUAL,
                        actor=ActorType.USER,
                        reason_code="review_edited_accept",
                        derived_from_record_id=current.record_id if current is not None else None,
                    ),
                    "updated_at": self._now(),
                }
            )
        self._validate_server_controls(record.controls)
        self._ensure_semantic_key_available(
            record,
            excluding_record_id=None if current is None else current.record_id,
        )
        expected_record_version = None if current is None else current.version_id
        try:
            receipt = self._repository.accept_proposal_and_record(
                profile_id,
                proposal_id,
                record,
                self._next_manifest(manifest),
                expected_record_version=expected_record_version,
                expected_manifest_version=manifest.current_version_id,
            )
        except ProfileSemanticKeyCollisionError as exc:
            raise ProfileKeyCollisionError("Active semantic key already exists") from exc
        except ConcurrentProfileUpdateError as exc:
            raise ProfileConflictError("Proposal target changed") from exc
        if receipt.state is ProposalState.EXPIRED:
            raise ValueError("proposal has expired")
        return receipt, record

    def get_runtime_policy(self) -> RuntimePolicyVersion:
        """Return the server-local profile enablement policy and version."""

        profile_id = self._profile_id()
        value = self._repository.get_runtime_policy(
            profile_id,
            PROFILE_RUNTIME_POLICY_ID,
        )
        if value is None:
            return RuntimePolicyVersion(version_id=None, enabled=False)
        version_id, payload = value
        try:
            policy = ServerRuntimePolicy.model_validate(payload)
        except ValidationError:
            raise ProfileIntegrityError("Runtime policy validation failed") from None
        return RuntimePolicyVersion(version_id=version_id, enabled=policy.enabled)

    def set_runtime_enabled(
        self,
        enabled: bool,
        *,
        expected_version_id: str | None,
    ) -> RuntimePolicyVersion:
        """Set server-local agent profile use with optimistic concurrency."""

        manifest = self._writable_manifest()
        profile_id = manifest.profile_id
        version_id = self._id_factory("runtime-version")
        policy = ServerRuntimePolicy(enabled=enabled)
        try:
            self._repository.set_runtime_policy(
                profile_id,
                PROFILE_RUNTIME_POLICY_ID,
                version_id=version_id,
                expected_version_id=expected_version_id,
                expected_manifest_version=manifest.current_version_id,
                policy=policy.model_dump(mode="json"),
            )
        except ConcurrentProfileUpdateError as exc:
            raise ProfileConflictError("Personal context runtime policy changed") from exc
        return RuntimePolicyVersion(version_id=version_id, enabled=enabled)

    def _export_snapshot(
        self,
        *,
        scope_ids: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        manifest = self._manifest()
        scopes = self.list_scopes()
        selected = {scope.scope_id for scope in scopes}
        if scope_ids is not None:
            requested = set(scope_ids)
            if not requested.issubset(selected):
                raise KeyError("Personal context scope not found")
            selected = requested
        records = tuple(
            record
            for record in self._repository.list_records(manifest.profile_id)
            if record.scope_id in selected
        )
        return {
            "schema_version": 1,
            "manifest": manifest.model_dump(mode="json"),
            "scopes": [scope.model_dump(mode="json") for scope in scopes if scope.scope_id in selected],
            "records": [record.model_dump(mode="json") for record in records],
        }

    def export_plaintext(
        self,
        *,
        confirmation: str,
        scope_ids: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        """Return an explicitly confirmed human-readable canonical snapshot."""

        require_confirmation(confirmation, PLAINTEXT_EXPORT_CONFIRMATION)
        return self._export_snapshot(scope_ids=scope_ids)

    def export_recovery(
        self,
        *,
        confirmation: str,
        passphrase: str,
    ) -> dict[str, str]:
        """Return an explicitly confirmed passphrase-encrypted recovery snapshot."""

        require_confirmation(confirmation, RECOVERY_EXPORT_CONFIRMATION)
        return encrypt_recovery_export(
            self._export_snapshot(),
            passphrase=passphrase,
        )

    def purge_profile(
        self,
        *,
        mode: str,
        confirmation: str,
        expected_purge_generation: int,
    ) -> ProfileManifest:
        """Advance the global purge barrier or refuse device-local deletion."""

        if mode == "local_copy":
            raise ProfileUnsupportedOperationError("server_local_copy_unsupported")
        if mode != "everywhere":
            raise ValueError("purge mode must be everywhere")
        if confirmation != "DELETE EVERYWHERE":
            raise ValueError("confirmation must be exactly 'DELETE EVERYWHERE'")
        manifest = self._manifest()
        no_content = not self._repository.list_scopes(manifest.profile_id, limit=1)
        if (
            no_content
            and manifest.purge_generation in (expected_purge_generation, expected_purge_generation + 1)
            and self._repository.current_signed_purge_barrier(
                manifest.profile_id, purge_generation=manifest.purge_generation,
            ) is not None
        ):
            # A signed purge already advanced the barrier; confirming again only resumes it.
            if self._resume_signed_purge is not None and self._resume_signed_purge():
                return manifest
            raise ProfileUnsupportedOperationError("profile_purge_pending")
        if manifest.purge_generation != expected_purge_generation:
            existing_intent = self._repository.direct_purge_cleanup(
                manifest.profile_id,
                purge_generation=manifest.purge_generation,
            )
            if (
                manifest.purge_generation == expected_purge_generation + 1
                and existing_intent is not None
                and existing_intent.old_generation_through == expected_purge_generation
            ):
                self._run_direct_purge_cleanup(
                    profile_id=manifest.profile_id,
                    purge_generation=manifest.purge_generation,
                )
                self._relay_after_commit(manifest.profile_id)
                return manifest
            raise ProfileConflictError("Personal context purge generation changed")
        if no_content:
            raise ProfileUnsupportedOperationError("profile_purge_pending")
        next_manifest = self._next_manifest(manifest)
        barrier = ProfileManifest.model_validate(
            {
                **next_manifest.model_dump(mode="python"),
                "purge_generation": manifest.purge_generation + 1,
            }
        )
        try:
            self._repository.purge_profile(
                barrier,
                expected_manifest_version=manifest.current_version_id,
                journal_destruction_authorization=_DIRECT_CONFIRMED_FULL_PROFILE_PURGE,
            )
        except ConcurrentProfileUpdateError as exc:
            raise ProfileConflictError("Personal context profile changed") from exc
        self._run_direct_purge_cleanup(
            profile_id=manifest.profile_id,
            purge_generation=barrier.purge_generation,
        )
        self._relay_after_commit(manifest.profile_id)
        return barrier

    def matches_purge_request_signature(
        self, identity: PurgeRequestIdentity, signature_digest: str,
    ) -> bool:
        """Authenticate exact retry proof without consulting the retired device key."""

        return self._repository.matches_purge_request_signature(self._profile_id(), identity, signature_digest)

    def read_verified_purge_request(
        self, identity: PurgeRequestIdentity, signature_digest: str,
    ) -> PurgeRequestReceipt | None:
        """Resume only an exact durable request, without invoking the mutation path."""

        return self._repository.read_verified_purge_request(self._profile_id(), identity, signature_digest)

    def current_signed_purge_barrier(
        self, profile_id: str, *, purge_generation: int,
    ) -> SignedPurgeBarrierState | None:
        """Return the signed request's committed barrier for this profile only."""

        if profile_id != self._profile_id():
            raise PermissionError("signed purge profile scope is invalid")
        return self._repository.current_signed_purge_barrier(profile_id, purge_generation=purge_generation)

    def purge_verified_request(
        self, identity: PurgeRequestIdentity, *, verified_signature_digest: str,
    ) -> PurgeRequestReceipt:
        """Commit or replay a linked-device purge; Sync relays after fencing its dataset."""

        profile_id = self._profile_id()
        replay = self._repository.read_verified_purge_request(profile_id, identity, verified_signature_digest)
        if replay is not None:
            return replay
        manifest = self._repository.get_manifest(profile_id)
        if manifest is None:
            raise ProfileIntegrityError("Personal Context manifest is unavailable")
        barrier = self._next_manifest(manifest).model_copy(
            update={"purge_generation": manifest.purge_generation + 1}
        )
        try:
            receipt = self._repository.purge_profile(
                barrier,
                expected_manifest_version=manifest.current_version_id,
                request_identity=identity,
                verified_signature_digest=verified_signature_digest,
            )
        except ConcurrentProfileUpdateError as exc:
            raise ProfileConflictError(str(exc)) from exc
        if receipt is None:
            raise ProfileIntegrityError("Signed purge receipt was not committed")
        return receipt

    def finish_signed_purge_cleanup(
        self,
        identity: PurgeRequestIdentity | None,
        *,
        verified_signature_digest: str | None,
        barrier: SignedPurgeBarrierState,
        user_id: str,
        dataset_id: str,
        store: object,
        database: object,
        cleanup: Callable[[object], object],
    ) -> PurgeRequestReceipt:
        """Run scoped retention cleanup after Sync verifies every eligible barrier ACK.

        An exact control ACK may resume the already committed signed request
        without holding its signature. The destructive Sync transaction still
        enforces the ACK gate using the capability's exact signed barrier.
        """

        if barrier.profile_id != self._profile_id():
            raise PermissionError("signed purge profile scope is invalid")
        receipt, claim = self._repository.claim_signed_purge_cleanup(
            identity,
            verified_signature_digest=verified_signature_digest,
            barrier=barrier,
            owner_token=str(uuid.uuid4()),
            user_id=user_id,
            dataset_id=dataset_id,
            store=store,
            database=database,
        )
        if claim is None:
            return receipt
        completed = False
        try:
            if cleanup(claim) is False:
                return receipt
            if not self._repository.checkpoint_direct_purge_storage():
                raise PersonalContextError("Personal Context retention checkpoint is incomplete")
            completed = True
        finally:
            self._repository.settle_signed_purge_cleanup(claim, completed=completed)
        return replace(receipt, state="acknowledged")
