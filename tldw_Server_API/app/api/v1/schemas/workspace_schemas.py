"""Pydantic schemas for workspace CRUD."""
from __future__ import annotations

import json
import math
import re
from datetime import date
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    RootModel,
    StrictBool,
    StrictInt,
    StrictStr,
    TypeAdapter,
    field_validator,
    model_validator,
)

from tldw_Server_API.app.core.Workspaces.eligibility import (
    WorkspaceEligibilityOperation,
    WorkspaceEligibilityOperationCategory,
    WorkspaceEligibilityPermissionState,
    WorkspaceEligibilityReasonCode,
    WorkspaceEligibilityRuntimeState,
)
from tldw_Server_API.app.core.Workspaces.membership_models import (
    WORKSPACE_MEMBERSHIP_MAX_METADATA_BYTES,
    WORKSPACE_MEMBERSHIP_MAX_PROVENANCE_BYTES,
    normalize_membership_json_object,
)
from tldw_Server_API.app.core.Workspaces.runtime_bindings import (
    normalize_runtime_binding_payload,
)

# Core-owned since TASK-13950.15; re-exported for the API layer.
from tldw_Server_API.app.core.Workspaces.workspace_schemas import (  # noqa: F401 - re-exported (TASK-13950.15)
    WorkspaceArtifactRedaction,
    WorkspaceArtifactResponse,
    WorkspaceArtifactReviewState,
    WorkspaceAssistantDefaultDegradedReason,
    WorkspaceAssistantDefaults,
    WorkspaceAssistantKind,
    WorkspaceEffectiveAssistantDefault,
    WorkspaceEffectiveAssistantDefaultSource,
    WorkspaceEffectiveAssistantDefaultStatus,
    WorkspaceOperationBase,
    WorkspaceOperationStatus,
    WorkspacePersonaMemoryMode,
)

WORKSPACE_MIGRATION_MAX_MANIFEST_BYTES = 256 * 1024
WORKSPACE_MIGRATION_MAX_DIAGNOSTICS_BYTES = 64 * 1024
WORKSPACE_MIGRATION_MAX_CHUNK_METADATA_BYTES = 64 * 1024
WORKSPACE_MIGRATION_MAX_CHUNK_BYTES = 2 * 1024 * 1024
WORKSPACE_MIGRATION_MAX_DECLARED_CHUNKS = 512
_SHA256_RE = re.compile(r"^[a-fA-F0-9]{64}$")

WorkspaceProfile = Literal["research", "project"]
WorkspaceKind = Literal["research_workspace", "project_workspace"]
WorkspaceResolutionStatus = Literal["complete", "partial", "failed"]
WorkspaceAttentionState = Literal[
    "ready",
    "setup_pending",
    "working",
    "needs_attention",
    "blocked",
    "archived",
]
WorkspaceProjectRootBackend = Literal["host_local", "sandbox_volume"]
WorkspaceProjectRootState = Literal[
    "not_configured",
    "provisioning",
    "attached",
    "unavailable",
    "missing",
    "detached",
    "failed",
    "cleanup_pending",
    "archived",
]
WorkspaceMembershipResourceType = Literal[
    "workspace_note",
    "media",
    "workspace_source",
    "workspace_artifact",
    "chat",
    "prompt",
    "workflow",
    "watchlist",
    "acp_session",
    "sandbox_session",
]
WorkspaceMembershipRole = Literal[
    "member",
    "source",
    "artifact",
    "conversation",
    "runtime",
    "reference",
]
WorkspaceMembershipTransferPolicy = Literal["link", "copy", "promote", "import"]

WorkspaceSourceSavedViewType = Literal["pdf", "video", "audio", "website", "document", "text"]
WorkspaceSourceSavedViewStatus = Literal["processing", "ready", "error"]
WorkspaceSourceSavedViewReviewState = Literal["unset", "needs_review", "reviewed"]
WorkspaceSourceSavedViewLifecycleState = Literal[
    "queued",
    "ingesting",
    "extracting",
    "chunking",
    "indexing",
    "queryable",
    "partially_queryable",
    "failed",
    "retrying",
    "missing_media",
    "blocked_by_permissions",
    "unknown",
]
WorkspaceSourceSavedViewDateField = Literal["added_at", "source_created_at"]
WorkspaceSourceSavedViewSort = Literal[
    "manual",
    "name_asc",
    "name_desc",
    "added_desc",
    "added_asc",
    "source_created_desc",
    "source_created_asc",
    "file_size_desc",
    "file_size_asc",
    "duration_desc",
    "duration_asc",
    "page_count_desc",
    "page_count_asc",
]
WorkspaceSourceSavedViewInvalidReason = Literal[
    "invalid_json",
    "invalid_state",
    "unsupported_schema_version",
]

_SOURCE_VIEW_TYPES = ("pdf", "video", "audio", "website", "document", "text")
_SOURCE_VIEW_STATUSES = ("processing", "ready", "error")
_SOURCE_VIEW_REVIEW_STATES = ("unset", "needs_review", "reviewed")
_SOURCE_VIEW_LIFECYCLE_STATES = (
    "queued",
    "ingesting",
    "extracting",
    "chunking",
    "indexing",
    "queryable",
    "partially_queryable",
    "failed",
    "retrying",
    "missing_media",
    "blocked_by_permissions",
    "unknown",
)
_SOURCE_VIEW_MAX_INTEGER = 2_147_483_647
SourceViewSchemaVersionV1 = Annotated[StrictInt, Field(ge=1, le=1)]
SourceViewOptimisticVersion = Annotated[StrictInt, Field(ge=1, le=_SOURCE_VIEW_MAX_INTEGER)]
SourceViewStoredSchemaVersion = Annotated[StrictInt, Field(ge=1, le=_SOURCE_VIEW_MAX_INTEGER)]
SourceViewNonnegativeNumber = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class WorkspaceSourceSavedViewStateV1(BaseModel):
    """Canonical version-one source-list filter and sort state."""

    model_config = ConfigDict(extra="forbid")

    type_filters: list[WorkspaceSourceSavedViewType] = Field(default_factory=list)
    status_filters: list[WorkspaceSourceSavedViewStatus] = Field(default_factory=list)
    review_state_filters: list[WorkspaceSourceSavedViewReviewState] = Field(default_factory=list)
    lifecycle_state_filters: list[WorkspaceSourceSavedViewLifecycleState] = Field(default_factory=list)
    date_field: WorkspaceSourceSavedViewDateField = "added_at"
    date_from: StrictStr | None = None
    date_to: StrictStr | None = None
    require_url: StrictBool = False
    require_file_size: StrictBool = False
    require_duration: StrictBool = False
    require_page_count: StrictBool = False
    file_size_min: SourceViewNonnegativeNumber | None = None
    file_size_max: SourceViewNonnegativeNumber | None = None
    duration_min: SourceViewNonnegativeNumber | None = None
    duration_max: SourceViewNonnegativeNumber | None = None
    page_count_min: SourceViewNonnegativeNumber | None = None
    page_count_max: SourceViewNonnegativeNumber | None = None
    sort: WorkspaceSourceSavedViewSort = "manual"

    @field_validator("type_filters")
    @classmethod
    def _canonicalize_types(
        cls, value: list[WorkspaceSourceSavedViewType]
    ) -> list[WorkspaceSourceSavedViewType]:
        """Return type filters in canonical wire order without duplicates."""
        return [item for item in _SOURCE_VIEW_TYPES if item in value]

    @field_validator("status_filters")
    @classmethod
    def _canonicalize_statuses(
        cls, value: list[WorkspaceSourceSavedViewStatus]
    ) -> list[WorkspaceSourceSavedViewStatus]:
        """Return status filters in canonical wire order without duplicates."""
        return [item for item in _SOURCE_VIEW_STATUSES if item in value]

    @field_validator("review_state_filters")
    @classmethod
    def _canonicalize_review_states(
        cls, value: list[WorkspaceSourceSavedViewReviewState]
    ) -> list[WorkspaceSourceSavedViewReviewState]:
        """Return review-state filters in canonical wire order without duplicates."""
        return [item for item in _SOURCE_VIEW_REVIEW_STATES if item in value]

    @field_validator("lifecycle_state_filters")
    @classmethod
    def _canonicalize_lifecycle_states(
        cls, value: list[WorkspaceSourceSavedViewLifecycleState]
    ) -> list[WorkspaceSourceSavedViewLifecycleState]:
        """Return lifecycle filters in canonical wire order without duplicates."""
        return [item for item in _SOURCE_VIEW_LIFECYCLE_STATES if item in value]

    @field_validator("date_from", "date_to")
    @classmethod
    def _validate_calendar_date(cls, value: str | None) -> str | None:
        """Require an exact ISO calendar date when a bound is present."""
        if value is None:
            return None
        try:
            parsed = date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError("must be a real YYYY-MM-DD calendar date") from exc
        if parsed.isoformat() != value:
            raise ValueError("must be a real YYYY-MM-DD calendar date")
        return value

    @field_validator(
        "file_size_min",
        "file_size_max",
        "duration_min",
        "duration_max",
        "page_count_min",
        "page_count_max",
        mode="before",
    )
    @classmethod
    def _validate_nonnegative_number(cls, value: Any) -> float | None:
        """Normalize finite nonnegative JSON numbers for persisted filters."""
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("must be a JSON integer or number")
        try:
            normalized = float(value)
        except (OverflowError, ValueError) as exc:
            raise ValueError("must be finite and nonnegative") from exc
        if not math.isfinite(normalized) or normalized < 0:
            raise ValueError("must be finite and nonnegative")
        return normalized

    @model_validator(mode="after")
    def _validate_ranges(self) -> WorkspaceSourceSavedViewStateV1:
        """Require every persisted lower bound to precede its upper bound."""
        if self.date_from is not None and self.date_to is not None and self.date_from > self.date_to:
            raise ValueError("date_from must be less than or equal to date_to")
        for minimum, maximum in (
            ("file_size_min", "file_size_max"),
            ("duration_min", "duration_max"),
            ("page_count_min", "page_count_max"),
        ):
            lower = getattr(self, minimum)
            upper = getattr(self, maximum)
            if lower is not None and upper is not None and lower > upper:
                raise ValueError(f"{minimum} must be less than or equal to {maximum}")
        return self


class WorkspaceSourceSavedViewCreateRequest(BaseModel):
    """Create one named V1 source view."""

    model_config = ConfigDict(extra="forbid")

    name: StrictStr = Field(min_length=1, max_length=120)
    schema_version: SourceViewSchemaVersionV1
    state: WorkspaceSourceSavedViewStateV1

    @field_validator("name", mode="before")
    @classmethod
    def _trim_name(cls, value: Any) -> Any:
        """Trim saved-view display names before length validation."""
        return value.strip() if isinstance(value, str) else value


class _WorkspaceSourceSavedViewPatchBase(BaseModel):
    """Strict common fields for every valid saved-view patch shape."""

    model_config = ConfigDict(extra="forbid")

    version: SourceViewOptimisticVersion


class WorkspaceSourceSavedViewRenamePatch(_WorkspaceSourceSavedViewPatchBase):
    """Rename-only saved-view patch."""

    name: StrictStr = Field(min_length=1, max_length=120)

    @field_validator("name", mode="before")
    @classmethod
    def _trim_name(cls, value: Any) -> Any:
        """Trim saved-view display names before length validation."""
        return value.strip() if isinstance(value, str) else value


class WorkspaceSourceSavedViewStatePatch(_WorkspaceSourceSavedViewPatchBase):
    """State-only saved-view patch with its required schema version."""

    schema_version: SourceViewSchemaVersionV1
    state: WorkspaceSourceSavedViewStateV1


class WorkspaceSourceSavedViewCombinedPatch(_WorkspaceSourceSavedViewPatchBase):
    """Atomic saved-view rename and state replacement."""

    name: StrictStr = Field(min_length=1, max_length=120)
    schema_version: SourceViewSchemaVersionV1
    state: WorkspaceSourceSavedViewStateV1

    @field_validator("name", mode="before")
    @classmethod
    def _trim_name(cls, value: Any) -> Any:
        """Trim saved-view display names before length validation."""
        return value.strip() if isinstance(value, str) else value


class WorkspaceSourceSavedViewPatchRequest(
    RootModel[
        WorkspaceSourceSavedViewRenamePatch
        | WorkspaceSourceSavedViewStatePatch
        | WorkspaceSourceSavedViewCombinedPatch
    ]
):
    """Every structurally valid saved-view PATCH body."""


class _WorkspaceSourceSavedViewResponseBase(BaseModel):
    """Metadata shared by valid and recoverable-invalid responses."""

    model_config = ConfigDict(extra="forbid")

    id: str
    workspace_id: str
    name: str
    schema_version: SourceViewStoredSchemaVersion
    version: SourceViewOptimisticVersion
    created_at: str
    updated_at: str


class WorkspaceSourceSavedViewValidResponse(_WorkspaceSourceSavedViewResponseBase):
    """Saved view with a canonical applicable state."""

    state: WorkspaceSourceSavedViewStateV1
    valid: Literal[True]
    invalid_reason: None


class WorkspaceSourceSavedViewInvalidResponse(_WorkspaceSourceSavedViewResponseBase):
    """Saved view retained for reset or deletion after state recovery failed."""

    state: None
    valid: Literal[False]
    invalid_reason: WorkspaceSourceSavedViewInvalidReason


class WorkspaceSourceSavedViewResponse(
    RootModel[WorkspaceSourceSavedViewValidResponse | WorkspaceSourceSavedViewInvalidResponse]
):
    """Structurally valid saved-view response union."""


class WorkspaceSourceSavedViewNotFoundResponse(BaseModel):
    """No-leak response for inaccessible workspaces or views."""

    model_config = ConfigDict(extra="forbid")

    detail: Literal["Source view not found"]


class WorkspaceSourceSavedViewNameExistsDetail(BaseModel):
    """Owned duplicate-name metadata."""

    model_config = ConfigDict(extra="forbid")

    code: Literal["source_view_name_exists"]
    view_id: str
    version: SourceViewOptimisticVersion


class WorkspaceSourceSavedViewLimitReachedDetail(BaseModel):
    """Per-workspace saved-view limit metadata."""

    model_config = ConfigDict(extra="forbid")

    code: Literal["source_view_limit_reached"]
    limit: Literal[100]


class WorkspaceSourceSavedViewVersionConflictDetail(BaseModel):
    """Optimistic-lock conflict metadata."""

    model_config = ConfigDict(extra="forbid")

    code: Literal["source_view_version_conflict"]
    view_id: str
    current_version: SourceViewOptimisticVersion


WorkspaceSourceSavedViewConflictDetail = Annotated[
    WorkspaceSourceSavedViewNameExistsDetail
    | WorkspaceSourceSavedViewLimitReachedDetail
    | WorkspaceSourceSavedViewVersionConflictDetail,
    Field(discriminator="code"),
]


class WorkspaceSourceSavedViewConflictResponse(BaseModel):
    """Typed conflict envelope returned by create and patch."""

    model_config = ConfigDict(extra="forbid")

    detail: WorkspaceSourceSavedViewConflictDetail


class WorkspaceSourceSavedViewListResponse(BaseModel):
    """Deterministically ordered personal saved source views."""

    items: list[WorkspaceSourceSavedViewResponse]


def _json_size_bytes(value: Any) -> int:
    return len(
        json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    )


def _validate_sha256(value: str) -> str:
    if not _SHA256_RE.fullmatch(value):
        raise ValueError("must be a 64-character SHA-256 hex digest")
    return value.lower()


def _validate_json_size(value: Any, *, field_name: str, max_bytes: int) -> Any:
    try:
        size = _json_size_bytes(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be JSON serializable") from exc
    if size > max_bytes:
        raise ValueError(f"{field_name} exceeds {max_bytes} bytes")
    return value


class WorkspaceUpsertRequest(BaseModel):
    name: str
    description: str | None = None
    archived: bool = False
    study_materials_policy: Literal["general", "workspace"] = "general"
    workspace_profile: WorkspaceProfile = "research"

    @model_validator(mode="before")
    @classmethod
    def _reject_explicit_none_input(cls, value: Any) -> Any:
        """Reject the derived choice field without changing legacy extra handling."""
        if isinstance(value, dict) and "assistant_defaults_explicit_none" in value:
            raise ValueError("assistant_defaults_explicit_none is read-only; use assistant_defaults in PATCH")
        return value


class WorkspacePatchRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    archived: bool | None = None
    study_materials_policy: Literal["general", "workspace"] | None = None
    workspace_profile: WorkspaceProfile | None = None
    banner_title: str | None = None
    banner_subtitle: str | None = None
    banner_color: str | None = None
    audio_provider: str | None = None
    audio_model: str | None = None
    audio_voice: str | None = None
    audio_speed: float | None = None
    assistant_defaults: WorkspaceAssistantDefaults | None = None
    confirm_read_write_assistant_default: StrictBool | None = None
    version: int = Field(..., description="Current version for optimistic locking")

    @model_validator(mode="before")
    @classmethod
    def _reject_explicit_none_input(cls, value: Any) -> Any:
        """Require choice changes through assistant_defaults, including for null input."""
        if isinstance(value, dict) and "assistant_defaults_explicit_none" in value:
            raise ValueError("assistant_defaults_explicit_none is read-only; use assistant_defaults in PATCH")
        return value

    @model_validator(mode="after")
    def _validate_assistant_default_confirmation(self) -> WorkspacePatchRequest:
        if self.assistant_defaults is None:
            if self.confirm_read_write_assistant_default is not None:
                raise ValueError("confirm_read_write_assistant_default only applies to assistant_defaults")
            return self
        if self.assistant_defaults.persona_memory_mode == "read_write":
            if self.confirm_read_write_assistant_default is not True:
                raise ValueError("read_write assistant defaults require confirm_read_write_assistant_default=true")
            return self
        if self.confirm_read_write_assistant_default is not None:
            raise ValueError("confirm_read_write_assistant_default only applies to read_write assistant defaults")
        return self


class WorkspaceResponse(BaseModel):
    id: str
    source_selection_explicit: bool = False
    source_revision: str | None = None
    name: str | None = None
    description: str | None = None
    archived: bool = False
    study_materials_policy: Literal["general", "workspace"] = "general"
    workspace_profile: WorkspaceProfile = "research"
    deleted: bool = False
    banner_title: str | None = None
    banner_subtitle: str | None = None
    banner_color: str | None = None
    audio_provider: str | None = None
    audio_model: str | None = None
    audio_voice: str | None = None
    audio_speed: float | None = None
    assistant_defaults: WorkspaceAssistantDefaults | None = None
    assistant_defaults_explicit_none: bool = Field(
        default=False,
        description="Stored opt-out derived from assistant_defaults writes, not a writable request field",
        json_schema_extra={"readOnly": True},
    )
    effective_assistant_default: WorkspaceEffectiveAssistantDefault
    created_at: str
    last_modified: str
    version: int


class WorkspaceListResponse(BaseModel):
    items: list[WorkspaceResponse]
    total: int


class WorkspaceDeletionStatusResponse(BaseModel):
    """Owner-visible canonical deletion state, without retained resource metadata."""

    workspace_id: str
    deleted: bool
    version: int


# --- Membership schemas ---

class WorkspaceMembershipCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resource_type: str = Field(..., min_length=1)
    resource_id: str = Field(..., min_length=1)
    role: WorkspaceMembershipRole = "member"
    label: str | None = Field(default=None, max_length=512)
    transfer_policy: WorkspaceMembershipTransferPolicy = "link"
    provenance: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("provenance")
    @classmethod
    def _validate_provenance_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            return normalize_membership_json_object(
                value,
                field_name="provenance",
                max_bytes=WORKSPACE_MEMBERSHIP_MAX_PROVENANCE_BYTES,
            )
        except ValueError as exc:
            raise ValueError(str(exc)) from exc

    @field_validator("metadata")
    @classmethod
    def _validate_membership_metadata_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            return normalize_membership_json_object(
                value,
                field_name="metadata",
                max_bytes=WORKSPACE_MEMBERSHIP_MAX_METADATA_BYTES,
            )
        except ValueError as exc:
            raise ValueError(str(exc)) from exc


class WorkspaceMembershipSummaryResponse(BaseModel):
    title: str | None = None
    subtitle: str | None = None
    href: str | None = None
    updated_at: str | None = None
    state: str = "available"
    metadata: dict[str, Any] = Field(default_factory=dict)


class WorkspaceMembershipResponse(BaseModel):
    workspace_id: str
    resource_type: WorkspaceMembershipResourceType
    resource_id: str
    role: WorkspaceMembershipRole
    label: str | None = None
    transfer_policy: WorkspaceMembershipTransferPolicy = "link"
    provenance: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    summary: WorkspaceMembershipSummaryResponse | None = None
    created_at: str
    updated_at: str
    version: int
    deleted: bool = False


class WorkspaceMembershipListSummary(BaseModel):
    total: int = 0
    by_resource_type: dict[str, int] = Field(default_factory=dict)
    by_role: dict[str, int] = Field(default_factory=dict)


class WorkspaceMembershipListResponse(BaseModel):
    workspace_id: str
    items: list[WorkspaceMembershipResponse]
    total: int
    next_cursor: str | None = None
    summary: WorkspaceMembershipListSummary = Field(default_factory=WorkspaceMembershipListSummary)


class WorkspaceResourceMembershipListResponse(BaseModel):
    resource_type: WorkspaceMembershipResourceType
    resource_id: str
    items: list[WorkspaceMembershipResponse]
    total: int
    next_cursor: str | None = None
    summary: WorkspaceMembershipListSummary = Field(default_factory=WorkspaceMembershipListSummary)


class WorkspaceContextMembershipSummary(BaseModel):
    total: int = 0
    by_resource_type: dict[str, int] = Field(default_factory=dict)
    by_role: dict[str, int] = Field(default_factory=dict)


# --- Activity/index schemas ---

WorkspaceIndexWarningSeverity = Literal["info", "warning", "error"]


class WorkspaceIndexOwnerSurface(BaseModel):
    label: str
    href: str


class WorkspaceIndexResourceGroup(BaseModel):
    resource_type: WorkspaceMembershipResourceType
    count: int = 0
    owner_surface: WorkspaceIndexOwnerSurface
    items: list[WorkspaceMembershipResponse] = Field(default_factory=list)
    next_cursor: str | None = None


class WorkspaceActivityEventResponse(BaseModel):
    workspace_id: str
    event_id: str
    event_type: str
    category: str
    actor_user_id: str | None = None
    resource_type: str | None = None
    resource_id: str | None = None
    summary: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    version: int = 1


class WorkspaceIndexRuntimeSummary(BaseModel):
    total: int = 0
    by_kind: dict[str, int] = Field(default_factory=dict)
    by_status: dict[str, int] = Field(default_factory=dict)
    bindings: list[dict[str, Any]] = Field(default_factory=list)


class WorkspaceIndexWarning(BaseModel):
    severity: WorkspaceIndexWarningSeverity = "warning"
    reason_code: str
    message: str
    resource_type: str | None = None
    resource_id: str | None = None
    action_href: str | None = None


class WorkspaceIndexResponse(BaseModel):
    workspace_id: str
    schema_version: int = 1
    generated_at: str
    workspace: WorkspaceResponse
    membership_summary: WorkspaceMembershipListSummary = Field(default_factory=WorkspaceMembershipListSummary)
    resource_groups: list[WorkspaceIndexResourceGroup] = Field(default_factory=list)
    runtime_summary: WorkspaceIndexRuntimeSummary = Field(default_factory=WorkspaceIndexRuntimeSummary)
    warnings: list[WorkspaceIndexWarning] = Field(default_factory=list)
    recent_activity: list[WorkspaceActivityEventResponse] = Field(default_factory=list)
    partial_errors: list[dict[str, Any]] = Field(default_factory=list)


# --- Eligibility schemas ---

class WorkspaceEligibilityCheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: WorkspaceEligibilityOperation
    resource_type: str = Field(..., min_length=1, max_length=80)
    resource_id: str = Field(..., min_length=1, max_length=512)
    active_workspace_id: str | None = Field(default=None, min_length=1, max_length=128)
    runtime_state: WorkspaceEligibilityRuntimeState
    permission_state: WorkspaceEligibilityPermissionState


class WorkspaceEligibilityRecoveryActionResponse(BaseModel):
    action: str
    label: str
    href: str | None = None


class WorkspaceEligibilityMembershipResponse(BaseModel):
    workspace_id: str
    resource_type: str
    resource_id: str
    role: str = "member"
    label: str | None = None


class WorkspaceEligibilityCheckResponse(BaseModel):
    allowed: bool
    reason_code: WorkspaceEligibilityReasonCode
    message: str
    operation: WorkspaceEligibilityOperation
    operation_category: WorkspaceEligibilityOperationCategory
    active_workspace_id: str | None = None
    resource_type: str
    resource_id: str
    global_visibility_preserved: bool = True
    recovery_actions: list[WorkspaceEligibilityRecoveryActionResponse] = Field(default_factory=list)
    membership: WorkspaceEligibilityMembershipResponse | None = None
    resource_workspace_ids: list[str] = Field(default_factory=list)


# --- Source schemas ---

WorkspaceSourceReviewState = Literal["unset", "needs_review", "reviewed"]
WorkspaceSourceCreateReviewState = Literal["unset", "needs_review"]


class WorkspaceSourceCreateRequest(BaseModel):
    id: str
    media_id: int
    title: str
    source_type: str
    url: str | None = None
    position: int = 0
    selected: bool | None = Field(
        default=None,
        description="Omit or send null to inherit workspace selection. A new source is selected in implicit-all mode.",
    )
    review_state: WorkspaceSourceCreateReviewState = "unset"


class WorkspaceSourceUpdateRequest(BaseModel):
    title: str | None = None
    source_type: str | None = None
    url: str | None = None
    position: int | None = None
    selected: bool | None = None
    review_state: WorkspaceSourceReviewState | None = None
    version: int = Field(..., description="Current version for optimistic locking")


class WorkspaceSourceReviewStateBatchRequest(BaseModel):
    source_ids: list[str] = Field(..., min_length=1, max_length=500)
    review_state: WorkspaceSourceReviewState

    @field_validator("source_ids")
    @classmethod
    def validate_source_ids(cls, value: list[str]) -> list[str]:
        """Reject blank source IDs without changing valid identifiers."""
        if any(not source_id.strip() for source_id in value):
            raise ValueError("source_ids entries must be non-empty strings")
        return value


class WorkspaceSourceResponse(BaseModel):
    id: str
    workspace_id: str
    media_id: int
    title: str
    source_type: str
    url: str | None = None
    position: int = 0
    selected: bool = True
    added_at: str
    review_state: WorkspaceSourceReviewState = "unset"
    review_state_updated_at: str | None = None
    reviewed_at: str | None = None
    reviewed_by_user_id: str | None = None
    version: int


class WorkspaceSourceSelectionRequest(BaseModel):
    selected_ids: list[str] | None
    expected_revision: str | None = Field(default=None, min_length=1, max_length=128)


class WorkspaceSourceLayoutRequest(BaseModel):
    expected_revision: str = Field(min_length=1, max_length=128)
    ordered_ids: list[str] = Field(max_length=4096)
    remove_ids: list[str] = Field(max_length=4096)


class WorkspaceSourceReorderRequest(BaseModel):
    ordered_ids: list[str]


WorkspaceSourceLifecycleState = Literal[
    "queued",
    "ingesting",
    "extracting",
    "chunking",
    "indexing",
    "queryable",
    "partially_queryable",
    "failed",
    "retrying",
    "missing_media",
    "blocked_by_permissions",
]

WorkspaceCapabilityServiceState = Literal[
    "available",
    "private",
    "not_configured",
    "needs_approval",
    "unknown",
    "blocked",
    "degraded",
]


class WorkspaceSourceReadiness(BaseModel):
    metadata_ready: bool = False
    text_extracted: bool = False
    fts_ready: bool = False
    vector_ready: bool = False
    citation_ready: bool = False
    summary_ready: bool = False
    tool_accessible: bool = False


class WorkspaceSourceJobStatus(BaseModel):
    id: int | None = None
    uuid: str | None = None
    status: str | None = None
    job_type: str | None = None
    progress_percent: float | None = None
    progress_message: str | None = None
    error_code: str | None = None
    error_message: str | None = None


WorkspaceVectorAvailability = Literal[
    "not_configured", "unsupported", "needs_indexing", "ready", "unknown", "repair_required",
]


VectorOfferRevision = Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
VectorPredecessor = Annotated[
    StrictStr,
    Field(pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"),
]
VectorGeneration = Annotated[StrictInt, Field(gt=0)]


class _VectorOfferCommand(BaseModel):
    """Only the server-issued revision and exact action preconditions cross this boundary."""

    model_config = ConfigDict(extra="forbid")
    offer_revision: VectorOfferRevision


class VectorInitialCommand(_VectorOfferCommand):
    """Confirm an initial index for this binding."""

    action: Literal["initial"]


class VectorRetryCommand(_VectorOfferCommand):
    """Confirm a successor for the named failed or cancelled attempt."""

    action: Literal["retry"]
    predecessor_uuid: VectorPredecessor


class VectorRebuildCommand(_VectorOfferCommand):
    """Confirm replacement of a verified lost publication."""

    action: Literal["rebuild"]
    predecessor_uuid: VectorPredecessor
    generation: VectorGeneration


class VectorRecheckCommand(_VectorOfferCommand):
    """Check an existing generation without dispatching paid work."""

    action: Literal["recheck"]
    generation: VectorGeneration


class VectorIndexCommand(RootModel[Annotated[
    VectorInitialCommand | VectorRetryCommand | VectorRebuildCommand | VectorRecheckCommand,
    Field(discriminator="action"),
]]):
    """Closed, action-specific workspace source command."""


class WorkspaceVectorIndex(BaseModel):
    """Independent vector availability and observed activity for a source."""

    availability: WorkspaceVectorAvailability
    activity: Literal["idle", "queued", "processing", "verifying", "failed", "cancelled", "unknown"]
    reason: str
    blocked_reason: Literal[
        "vector_worker_unavailable", "vector_queue_paused", "vector_route_unavailable",
        "vector_storage_unavailable", "vector_refresh_required", "vector_permission_denied",
        "vector_limit", "vector_chunk_too_long", "vector_proof_uncertain", "jobs_unavailable",
    ] | None = None
    verified_at: str | None = None
    action: Literal["initial", "retry", "rebuild", "recheck"] | None = None
    offer_revision: VectorOfferRevision | None = None
    provider: str | None = None
    model: str | None = None
    destination: Literal["local", "remote"] | None = None
    predecessor_uuid: VectorPredecessor | None = None
    generation: VectorGeneration | None = None


class WorkspaceVectorSummary(BaseModel):
    """Coverage of the effective selection, not all attached sources."""

    availability: WorkspaceVectorAvailability
    selected: int = Field(ge=0)
    verified: int = Field(ge=0)


class WorkspaceSourceStatusResponse(BaseModel):
    id: str
    workspace_id: str
    media_id: int | None = None
    catalog_item_version: int | None = Field(default=None, ge=1)
    title: str
    source_type: str
    url: str | None = None
    selected: bool = True
    review_state: WorkspaceSourceReviewState = "unset"
    review_state_updated_at: str | None = None
    reviewed_at: str | None = None
    reviewed_by_user_id: str | None = None
    state: WorkspaceSourceLifecycleState
    status_reason: str
    readiness: WorkspaceSourceReadiness
    progress_percent: float | None = None
    progress_message: str | None = None
    job: WorkspaceSourceJobStatus | None = None
    vector_index: WorkspaceVectorIndex | None = None
    next_action: str | None = None
    retry_eligible: bool = False
    stale: bool = False
    updated_at: str = ""


class VectorIndexCommandResponse(BaseModel):
    """A command receipt and the current projection, independent of that receipt."""

    outcome: Literal["accepted", "replayed", "checked"]
    job_uuid: str | None
    source: WorkspaceSourceStatusResponse


class VectorIndexErrorDetail(BaseModel):
    """Public reason without request inputs or provider diagnostics."""

    code: str


class VectorIndexErrorResponse(BaseModel):
    """Error envelope for the vector command endpoint."""

    detail: VectorIndexErrorDetail


class WorkspaceSourceStatusSummary(BaseModel):
    vector_search: WorkspaceVectorSummary | None = None
    total: int = 0
    selected: int = 0
    queryable: int = 0
    partially_queryable: int = 0
    processing: int = 0
    failed: int = 0
    missing: int = 0


class WorkspaceSourceStatusListResponse(BaseModel):
    workspace_id: str
    sources: list[WorkspaceSourceStatusResponse]
    summary: WorkspaceSourceStatusSummary


class WorkspaceCapabilityService(BaseModel):
    state: WorkspaceCapabilityServiceState
    reason_code: str | None = None
    management_surface: str | None = None


class WorkspaceAllowedAction(BaseModel):
    allowed: bool
    reason_code: str | None = None


class WorkspaceContextPartialError(BaseModel):
    scope: str = "workspace"
    code: str = "dependency_resolution_partial"
    message: str = ""


class WorkspaceResolution(BaseModel):
    status: WorkspaceResolutionStatus = "complete"
    partial_errors: list[WorkspaceContextPartialError] = Field(default_factory=list)


class WorkspaceFileInventory(BaseModel):
    state: str | None = None
    indexed_file_count: int | None = None
    total_file_count: int | None = None
    updated_at: str | None = None
    available: bool = False


class WorkspaceProjectRoot(BaseModel):
    state: WorkspaceProjectRootState = "not_configured"
    root_id: str | None = None
    backend: WorkspaceProjectRootBackend | None = None
    display_name: str | None = None
    path_hint: str | None = None
    git_state: str | None = None
    file_inventory_state: str | None = None
    file_inventory: WorkspaceFileInventory = Field(default_factory=WorkspaceFileInventory)
    indexing_state: str | None = None
    sandbox_mount_state: str | None = None
    mcp_trust_state: str | None = None


class WorkspacePrimaryRootAttachRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: WorkspaceProjectRootBackend
    root_id: str | None = None
    absolute_root: str | None = None
    sandbox_volume_id: str | None = None
    display_name: str | None = Field(default=None, max_length=120)
    replace_existing: StrictBool = False
    expected_workspace_version: int | None = Field(default=None, ge=1)
    strict_sandbox_validation: StrictBool = False


class WorkspaceSandboxRootProvisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    display_name: str | None = Field(default=None, max_length=120)
    requested_runtime: str | None = Field(default=None, max_length=80)
    root_id: str | None = Field(default=None, max_length=128)
    replace_existing: StrictBool = False
    expected_workspace_version: int | None = Field(default=None, ge=1)


WorkspaceFileInventoryState = Literal[
    "not_started",
    "queued",
    "scanning",
    "current",
    "partial",
    "stale",
    "failed",
    "disabled",
]
WorkspaceFileInventoryEntryKind = Literal["file", "directory", "symlink", "other"]


class WorkspaceFileInventoryScanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    force: StrictBool = False
    expected_root_version: int | None = Field(default=None, ge=1)


class WorkspaceFileInventoryJobStatus(BaseModel):
    id: int | None = None
    uuid: str | None = None
    status: str | None = None
    job_type: str | None = None
    progress_percent: float | None = None
    progress_message: str | None = None
    error_message: str | None = None


class WorkspaceFileInventoryCounts(BaseModel):
    files: int = 0
    directories: int = 0
    symlinks: int = 0
    ignored: int = 0
    indexing_candidates: int = 0
    diagnostics: int = 0
    total_entries: int = 0


class WorkspaceFileInventoryDiagnostic(BaseModel):
    code: str
    message: str
    path_hint: str | None = None


class WorkspaceFileInventoryStatusResponse(BaseModel):
    workspace_id: str
    root_id: str | None = None
    state: WorkspaceFileInventoryState
    durable_state: str | None = None
    stale: bool = False
    last_scan_id: str | None = None
    last_scan_started_at: str | None = None
    last_scan_completed_at: str | None = None
    root_version: int | None = None
    scan_root_version: int | None = None
    ignore_policy_fingerprint: str | None = None
    root_snapshot_token: str | None = None
    counts: WorkspaceFileInventoryCounts = Field(default_factory=WorkspaceFileInventoryCounts)
    diagnostics: list[WorkspaceFileInventoryDiagnostic] = Field(default_factory=list)
    job: WorkspaceFileInventoryJobStatus | None = None
    updated_at: str | None = None


class WorkspaceFileInventoryItemResponse(BaseModel):
    relative_path: str
    entry_kind: str
    size_bytes: int | None = None
    mtime_ns: int | None = None
    mode_bits: int | None = None
    extension: str | None = None
    mime_hint: str | None = None
    language_hint: str | None = None
    ignored: bool = False
    ignore_reason: str | None = None
    indexing_candidate: bool = False


class WorkspaceFileInventoryItemsResponse(BaseModel):
    workspace_id: str
    root_id: str | None = None
    items: list[WorkspaceFileInventoryItemResponse]
    next_cursor: str | None = None
    limit: int


class WorkspaceRuntimeBinding(BaseModel):
    service: str
    state: WorkspaceCapabilityServiceState
    reason_code: str | None = None
    management_surface: str | None = None


WorkspaceRuntimeBindingKind = Literal[
    "repo",
    "git_worktree",
    "local_path",
    "workspace_project_root",
    "acp_execution_workspace",
    "acp_session",
    "acp_run",
    "sandbox_root",
    "sandbox_session",
    "mcp_workspace_set",
    "remote_runtime",
]
WorkspaceRuntimeBindingOwnerDomain = Literal[
    "workspaces",
    "acp",
    "sandbox",
    "mcp",
    "jobs",
    "workflows",
    "watchlists",
    "external",
]
WorkspaceRuntimeBindingStatus = Literal[
    "ready",
    "missing",
    "inspect-only",
    "blocked",
    "provisioning",
    "unavailable",
    "detached",
    "conflict",
    "runtime-missing",
    "archived",
    "unsupported",
]
WorkspaceRuntimeBindingPortability = Literal[
    "reference",
    "metadata-only",
    "local-only",
    "copy",
]


class WorkspaceRuntimeBindingRedactionReport(BaseModel):
    redacted: bool = False
    redacted_fields: list[str] = Field(default_factory=list)
    rejected_fields: list[str] = Field(default_factory=list)


class WorkspaceRuntimeBindingDescriptorUpsertRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    _normalized_payload: dict[str, Any] = PrivateAttr(default_factory=dict)
    _persistence_payload: dict[str, Any] = PrivateAttr(default_factory=dict)

    binding_id: str = Field(..., min_length=1, max_length=128)
    binding_kind: str = Field(..., min_length=1, max_length=80)
    owner_domain: str = Field(..., min_length=1, max_length=80)
    locator_ref: str = Field(..., min_length=1, max_length=512)
    label: str | None = Field(default=None, max_length=512)
    status: str = Field(..., min_length=1, max_length=80)
    path_hint: str | None = Field(default=None, max_length=1024)
    portability: str = Field(..., min_length=1, max_length=80)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_runtime_binding_contract(self) -> WorkspaceRuntimeBindingDescriptorUpsertRequest:
        persistence_payload = self.model_dump()
        try:
            normalized = normalize_runtime_binding_payload(persistence_payload)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        self.binding_id = normalized["binding_id"]
        self.binding_kind = normalized["binding_kind"]
        self.owner_domain = normalized["owner_domain"]
        self.locator_ref = normalized["locator_ref"]
        self.label = normalized["label"]
        self.status = normalized["status"]
        self.path_hint = normalized["path_hint"]
        self.portability = normalized["portability"]
        self.metadata = normalized["metadata"]
        self._normalized_payload = normalized
        self._persistence_payload = persistence_payload
        return self

    def normalized_payload(self) -> dict[str, Any]:
        """Return the server-normalized runtime binding request fields."""
        return dict(self._normalized_payload)

    def persistence_payload(self) -> dict[str, Any]:
        """Return the original validated payload so persistence can derive redactions."""
        return dict(self._persistence_payload)


class WorkspaceRuntimeBindingDescriptorResponse(BaseModel):
    workspace_id: str
    binding_id: str
    binding_kind: WorkspaceRuntimeBindingKind
    owner_domain: WorkspaceRuntimeBindingOwnerDomain
    locator_ref: str
    label: str | None = None
    status: WorkspaceRuntimeBindingStatus
    path_hint: str | None = None
    portability: WorkspaceRuntimeBindingPortability
    metadata: dict[str, Any] = Field(default_factory=dict)
    redaction_report: WorkspaceRuntimeBindingRedactionReport = Field(
        default_factory=WorkspaceRuntimeBindingRedactionReport
    )
    created_by_user_id: str | None = None
    updated_by_user_id: str | None = None
    created_at: str
    updated_at: str
    deleted: bool = False
    version: int


class WorkspaceRuntimeBindingDescriptorListResponse(BaseModel):
    workspace_id: str
    items: list[WorkspaceRuntimeBindingDescriptorResponse]
    total: int


class WorkspaceOperationResponse(WorkspaceOperationBase):
    """Canonical operation response used by existing Workspace endpoints."""


class WorkspaceRootResponse(WorkspaceProjectRoot):
    workspace_id: str | None = None
    is_primary: bool = True
    version: int | None = None
    updated_at: str | None = None


class WorkspaceRootsResponse(BaseModel):
    workspace_id: str
    workspace_profile: WorkspaceProfile = "research"
    primary_root: WorkspaceRootResponse | None = None
    roots: list[WorkspaceRootResponse] = Field(default_factory=list)


class WorkspaceSandboxRootProvisionResponse(BaseModel):
    workspace_id: str
    workspace_profile: WorkspaceProfile = "project"
    operation: WorkspaceOperationResponse
    primary_root: WorkspaceRootResponse | None = None


class WorkspaceCapabilitiesResponse(BaseModel):
    versioned_quick_note_unlink: bool = True
    workspace_id: str
    workspace_profile: WorkspaceProfile = "research"
    workspace_kind: WorkspaceKind = "research_workspace"
    access_level: Literal["owner", "editor", "viewer"] = "owner"
    resolution: WorkspaceResolution = Field(default_factory=WorkspaceResolution)
    project_root: WorkspaceProjectRoot = Field(default_factory=WorkspaceProjectRoot)
    source_summary: WorkspaceSourceStatusSummary
    workspace_services: dict[str, WorkspaceCapabilityService]
    allowed_actions: dict[str, WorkspaceAllowedAction]


class WorkspaceSourcePreviewSummary(BaseModel):
    available: bool = False
    detail_href: str | None = None
    snippet_count: int | None = None
    total_chars: int | None = None
    unavailable_reason: str | None = None


class WorkspaceContextSource(WorkspaceSourceStatusResponse):
    position: int = 0
    added_at: str
    version: int
    preview: WorkspaceSourcePreviewSummary


class WorkspaceContextSources(BaseModel):
    items: list[WorkspaceContextSource]
    summary: WorkspaceSourceStatusSummary


class WorkspaceContextResponse(BaseModel):
    workspace_id: str
    workspace_profile: WorkspaceProfile = "research"
    workspace_kind: WorkspaceKind = "research_workspace"
    schema_version: int = 2
    generated_at: str
    workspace: WorkspaceResponse
    attention_state: WorkspaceAttentionState = "needs_attention"
    resolution: WorkspaceResolution = Field(default_factory=WorkspaceResolution)
    project_root: WorkspaceProjectRoot = Field(default_factory=WorkspaceProjectRoot)
    sources: WorkspaceContextSources
    capabilities: WorkspaceCapabilitiesResponse
    services: dict[str, WorkspaceCapabilityService]
    allowed_actions: dict[str, WorkspaceAllowedAction]
    active_jobs: list[WorkspaceSourceJobStatus] = Field(default_factory=list)
    active_operations: list[WorkspaceOperationResponse] = Field(default_factory=list)
    memberships: WorkspaceContextMembershipSummary = Field(default_factory=WorkspaceContextMembershipSummary)
    partial_errors: list[WorkspaceContextPartialError] = Field(default_factory=list)


WorkspaceSourcePreviewMode = Literal[
    "available",
    "pending",
    "failed",
    "missing_media",
    "empty",
]

WorkspaceSourcePreviewSnippetKind = Literal["content_excerpt", "chunk"]


class WorkspaceSourcePreviewSnippet(BaseModel):
    id: str
    source_id: str
    media_id: int | None = None
    kind: WorkspaceSourcePreviewSnippetKind
    text: str
    start_char: int | None = None
    end_char: int | None = None
    chunk_index: int | None = None
    chunk_uuid: str | None = None
    chunk_type: str | None = None


class WorkspaceSourcePreviewResponse(BaseModel):
    document_version_number: int | None = Field(default=None, ge=1)
    workspace_id: str
    source_id: str
    media_id: int | None = None
    title: str
    source_type: str
    url: str | None = None
    state: WorkspaceSourceLifecycleState
    status_reason: str
    readiness: WorkspaceSourceReadiness
    content_available: bool
    preview_mode: WorkspaceSourcePreviewMode
    unavailable_reason: str | None = None
    text_preview: str | None = None
    text_total_chars: int | None = None
    text_truncated: bool = False
    snippets: list[WorkspaceSourcePreviewSnippet] = Field(default_factory=list)
    generated_at: str


class StatusResponse(BaseModel):
    ok: bool = True


# --- Migration schemas ---

WorkspaceMigrationStatus = Literal["created", "finalized", "failed"]


class WorkspaceMigrationChunkDeclaration(BaseModel):
    id: str = Field(..., min_length=1, max_length=128)
    sha256: str
    byte_count: int = Field(..., ge=0, le=WORKSPACE_MIGRATION_MAX_CHUNK_BYTES)
    chunk_kind: str = Field(default="workspace_bundle", min_length=1, max_length=64)

    @field_validator("sha256")
    @classmethod
    def _validate_chunk_sha256(cls, value: str) -> str:
        return _validate_sha256(value)


class WorkspaceMigrationCreateRequest(BaseModel):
    id: str = Field(..., min_length=1, max_length=128)
    idempotency_key: str = Field(..., min_length=1, max_length=160)
    target_workspace_id: str = Field(..., min_length=1, max_length=128)
    target_workspace_name: str = Field(..., min_length=1, max_length=256)
    source_product: str = Field(default="research-workspace-webui", min_length=1, max_length=128)
    manifest_hash: str
    declared_chunks: list[WorkspaceMigrationChunkDeclaration] = Field(
        default_factory=list,
        max_length=WORKSPACE_MIGRATION_MAX_DECLARED_CHUNKS,
    )
    manifest: dict[str, Any] = Field(default_factory=dict)
    diagnostics: dict[str, Any] = Field(default_factory=dict)

    @field_validator("manifest_hash")
    @classmethod
    def _validate_manifest_hash(cls, value: str) -> str:
        return _validate_sha256(value)

    @field_validator("manifest")
    @classmethod
    def _validate_manifest_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_json_size(
            value,
            field_name="manifest",
            max_bytes=WORKSPACE_MIGRATION_MAX_MANIFEST_BYTES,
        )

    @field_validator("diagnostics")
    @classmethod
    def _validate_diagnostics_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_json_size(
            value,
            field_name="diagnostics",
            max_bytes=WORKSPACE_MIGRATION_MAX_DIAGNOSTICS_BYTES,
        )

    @model_validator(mode="after")
    def _validate_declared_chunk_ids(self) -> WorkspaceMigrationCreateRequest:
        ids = [chunk.id for chunk in self.declared_chunks]
        if len(ids) != len(set(ids)):
            raise ValueError("declared_chunks must use unique chunk ids")
        return self


class WorkspaceMigrationChunkUploadRequest(BaseModel):
    sha256: str
    byte_count: int = Field(..., ge=0, le=WORKSPACE_MIGRATION_MAX_CHUNK_BYTES)
    chunk_kind: str = Field(default="workspace_bundle", min_length=1, max_length=64)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("sha256")
    @classmethod
    def _validate_upload_sha256(cls, value: str) -> str:
        return _validate_sha256(value)

    @field_validator("metadata")
    @classmethod
    def _validate_metadata_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_json_size(
            value,
            field_name="metadata",
            max_bytes=WORKSPACE_MIGRATION_MAX_CHUNK_METADATA_BYTES,
        )


class WorkspaceMigrationFinalizeRequest(BaseModel):
    manifest_hash: str

    @field_validator("manifest_hash")
    @classmethod
    def _validate_finalize_manifest_hash(cls, value: str) -> str:
        return _validate_sha256(value)


class WorkspaceMigrationClientDeleteAckRequest(BaseModel):
    acknowledged_manifest_hash: str

    @field_validator("acknowledged_manifest_hash")
    @classmethod
    def _validate_ack_manifest_hash(cls, value: str) -> str:
        return _validate_sha256(value)


class WorkspaceMigrationChunkReceiptResponse(BaseModel):
    id: str
    migration_id: str
    sha256: str
    byte_count: int
    chunk_kind: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    status: Literal["accepted"] = "accepted"
    accepted_at: str


class WorkspaceMigrationResponse(BaseModel):
    id: str
    idempotency_key: str
    target_workspace_id: str
    target_workspace_name: str
    source_product: str
    manifest_hash: str
    status: WorkspaceMigrationStatus
    declared_chunk_count: int
    accepted_chunk_count: int
    missing_chunk_ids: list[str]
    client_delete_eligible: bool = False
    created_at: str
    updated_at: str
    finalized_at: str | None = None
    recovery_manifest: dict[str, Any] = Field(default_factory=dict)
    chunks: list[WorkspaceMigrationChunkReceiptResponse] = Field(default_factory=list)


# --- Artifact schemas ---

WorkspaceArtifactExportFormat = Literal["md", "html", "json"]


class WorkspaceArtifactCreateRequest(BaseModel):
    id: str
    artifact_type: str
    title: str
    status: str = "pending"
    content: str | None = None
    content_type: str = "text/markdown"
    preview_text: str | None = None
    summary: str | None = None
    review_state: WorkspaceArtifactReviewState = "draft"
    owner_scope: str = "user"
    owner_id: str | None = None
    project_id: str | None = None
    task_id: str | None = None
    source_collection_id: str | None = None
    producer_metadata: dict[str, Any] = Field(default_factory=dict)
    source_lineage: dict[str, Any] = Field(default_factory=dict)
    review_metadata: dict[str, Any] = Field(default_factory=dict)
    version_metadata: dict[str, Any] = Field(default_factory=dict)
    export_refs: list[dict[str, Any]] = Field(default_factory=list)
    redaction: WorkspaceArtifactRedaction = Field(default_factory=WorkspaceArtifactRedaction)
    schema_version: int = 1


class WorkspaceArtifactUpdateRequest(BaseModel):
    title: str | None = None
    status: str | None = None
    content: str | None = None
    content_type: str | None = None
    preview_text: str | None = None
    summary: str | None = None
    review_state: WorkspaceArtifactReviewState | None = None
    owner_scope: str | None = None
    owner_id: str | None = None
    project_id: str | None = None
    task_id: str | None = None
    source_collection_id: str | None = None
    producer_metadata: dict[str, Any] | None = None
    source_lineage: dict[str, Any] | None = None
    review_metadata: dict[str, Any] | None = None
    version_metadata: dict[str, Any] | None = None
    export_refs: list[dict[str, Any]] | None = None
    redaction: WorkspaceArtifactRedaction | None = None
    schema_version: int | None = None
    total_tokens: int | None = None
    total_cost_usd: float | None = None
    completed_at: str | None = None
    version: int = Field(..., description="Current version for optimistic locking")


class WorkspaceArtifactExportRequest(BaseModel):
    format: WorkspaceArtifactExportFormat
    artifact_version_id: str | None = Field(
        default=None,
        description="Optional artifact version id to export. Defaults to the current artifact version.",
    )


class WorkspaceArtifactExportResponse(BaseModel):
    workspace_id: str
    artifact_id: str
    artifact_version_id: str
    review_state: WorkspaceArtifactReviewState
    format: WorkspaceArtifactExportFormat
    content_type: str
    content: str
    bytes: int
    metadata: dict[str, Any] = Field(default_factory=dict)
    export_ref: dict[str, Any] = Field(default_factory=dict)
    generated_at: str


# --- Note schemas ---

class WorkspaceNoteCreateRequest(BaseModel):
    title: str = ""
    content: str = ""
    keywords: list[str] = Field(default_factory=list)


_WORKSPACE_NOTE_KEYWORDS = TypeAdapter(list[str])


class WorkspaceNoteUpdateRequest(WorkspaceNoteCreateRequest):
    """Edit the supplied fields at the given version. Omitted fields retain their values."""

    keywords_json: str = Field(
        default="[]",
        description="Legacy JSON-encoded string list. If keywords is also supplied, both lists must match.",
    )
    version: int = Field(..., description="Current version for optimistic locking")

    @model_validator(mode="after")
    def validate_keyword_representations(self) -> WorkspaceNoteUpdateRequest:
        if "keywords_json" in self.model_fields_set:
            legacy_keywords = _WORKSPACE_NOTE_KEYWORDS.validate_json(self.keywords_json)
            if "keywords" in self.model_fields_set and self.keywords != legacy_keywords:
                raise ValueError("keywords and keywords_json must contain the same list")
        return self


class WorkspaceNoteResponse(BaseModel):
    canonical_note_id: str | None = None
    canonical_version: int | None = None
    id: int
    workspace_id: str
    title: str
    content: str
    keywords_json: str = "[]"
    created_at: str
    last_modified: str
    version: int
