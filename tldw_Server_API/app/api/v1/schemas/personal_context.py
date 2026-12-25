"""Strict request and bounded collection schemas for Personal Context."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator
from tldw_profile_core import (
    ProfileControls,
    ProfilePayload,
    ProfileProposal,
    ProfileRecord,
    ProfileScope,
    SemanticKey,
)


class StrictRequest(BaseModel):
    """Base request that refuses accidental or future-unknown fields."""

    model_config = ConfigDict(extra="forbid")


class ProfileCreateRequest(StrictRequest):
    runtime_enabled: StrictBool = False


class WorkspaceScopeCreateRequest(StrictRequest):
    workspace_id: str = Field(min_length=1, max_length=128)
    label: str = Field(min_length=1, max_length=512)


class RecordCreateRequest(StrictRequest):
    scope_id: str = Field(min_length=1, max_length=128)
    payload: ProfilePayload
    semantic_key: SemanticKey | None = None
    controls: ProfileControls
    expires_at: datetime | None = None
    no_expiry: StrictBool = False


class RecordUpdateRequest(StrictRequest):
    expected_version_id: str = Field(min_length=1, max_length=128)
    payload: ProfilePayload | None = None
    semantic_key: SemanticKey | None = None
    controls: ProfileControls | None = None
    expires_at: datetime | None = None
    no_expiry: StrictBool | None = None

    @model_validator(mode="after")
    def require_mutation(self):
        mutable_fields = {
            "payload",
            "semantic_key",
            "controls",
            "expires_at",
            "no_expiry",
        }
        if not self.model_fields_set.intersection(mutable_fields):
            raise ValueError("record update requires at least one changed field")
        return self


class ExpectedVersionRequest(StrictRequest):
    expected_version_id: str = Field(min_length=1, max_length=128)


class ProposalReviewRequest(StrictRequest):
    action: Literal["accept", "reject"]
    payload: ProfilePayload | None = None

    @model_validator(mode="after")
    def validate_edited_payload(self):
        if self.action == "reject" and self.payload is not None:
            raise ValueError("payload edits are only permitted when accepting a proposal")
        return self


class RuntimeUpdateRequest(StrictRequest):
    enabled: StrictBool
    expected_version_id: str | None = Field(default=None, max_length=128)


class ExportRequest(StrictRequest):
    mode: Literal["plaintext", "recovery"]
    confirmation: str = Field(min_length=1, max_length=128)
    scope_ids: tuple[str, ...] | None = Field(default=None, max_length=100)
    passphrase: str | None = Field(default=None, max_length=1_024)

    @model_validator(mode="after")
    def validate_mode_fields(self):
        if self.mode == "recovery" and self.passphrase is None:
            raise ValueError("recovery export requires a passphrase")
        if self.mode == "recovery" and self.scope_ids is not None:
            raise ValueError("recovery export is whole-profile only")
        if self.mode == "plaintext" and self.passphrase is not None:
            raise ValueError("plaintext export does not accept a passphrase")
        return self


class PurgeRequest(StrictRequest):
    mode: Literal["local_copy", "everywhere"]
    confirmation: str = Field(min_length=1, max_length=128)
    expected_purge_generation: StrictInt = Field(ge=0)


class ScopeListResponse(BaseModel):
    items: tuple[ProfileScope, ...]


class RecordListResponse(BaseModel):
    items: tuple[ProfileRecord, ...]
    limit: int = Field(ge=1, le=20)


class ProposalListResponse(BaseModel):
    items: tuple[ProfileProposal, ...]
    limit: int = Field(ge=1, le=200)
    offset: int = Field(ge=0, le=1_000)


class ProposalReviewResponse(BaseModel):
    receipt: ProfileProposal
    record: ProfileRecord | None


class PersonalContextSnapshotExcludedCounts(BaseModel):
    user_only: int = Field(ge=0)
    expired: int = Field(ge=0)
    inactive_or_deleted: int = Field(ge=0)
    other_scope: int = Field(ge=0)
    runtime_disabled: int = Field(ge=0)


class PersonalContextSnapshotResponse(BaseModel):
    state: str
    runtime_enabled: bool
    runtime_policy_version: str | None = None
    manifest_version: str | None = None
    snapshot_version: str
    workspace_id: str | None = None
    pending_proposal_count: int = Field(ge=0)
    excluded_counts: PersonalContextSnapshotExcludedCounts
    items: tuple[ProfileRecord, ...]


class ExportResponse(BaseModel):
    mode: Literal["plaintext", "recovery"]
    data: dict[str, Any]
