"""Core-owned VN asset pack models, re-exported by the API schemas package (TASK-13950.15)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, field_validator

from tldw_Server_API.app.core.DB_Management.vn_asset_constants import (
    DEFAULT_VN_ASSET_SLOT_VARIANT_LIMIT,
    ITEM_REVIEW_STATUS_APPROVED,
    ITEM_REVIEW_STATUS_DRAFT,
    ITEM_REVIEW_STATUS_HIDDEN,
    ITEM_REVIEW_STATUS_REJECTED,
)

ReviewStatus = Literal["draft", "approved", "rejected", "hidden"]
SlotStatus = Literal[
    "planned",
    "queued",
    "generating",
    "reviewing",
    "approved",
    "failed",
    "skipped",
    "cancelled",
]


class VNAssetPackCreate(BaseModel):
    """Request body for creating VN asset pack metadata."""

    title: str = Field(..., min_length=1, max_length=500)
    primary_character_id: int = Field(..., ge=1)
    cast: dict[Literal["lead", "guest"], StrictInt] | None = Field(default=None, min_length=2, max_length=2)
    description: str | None = None
    content_rating: str = Field(default="general", min_length=1, max_length=100)
    source_world_book_ids: list[int] = Field(default_factory=list)
    scenario_notes: str | None = None
    style_prompt: str | None = None
    negative_prompt: str | None = None
    default_backend: str | None = None
    default_model: str | None = None
    default_dimensions: dict[str, Any] | None = None
    style_lock: dict[str, Any] | None = None
    generation_budget: dict[str, Any] | None = None
    apply_starter_matrix: bool = False
    starter_matrix_variant_count: int = Field(
        default=1,
        strict=True,
        ge=1,
        le=DEFAULT_VN_ASSET_SLOT_VARIANT_LIMIT,
    )


class VNAssetPackUpdate(BaseModel):
    """Request body for patching VN asset pack metadata."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, min_length=1, max_length=500)
    description: str | None = None
    content_rating: str | None = Field(default=None, min_length=1, max_length=100)
    source_world_book_ids: list[int] | None = None
    scenario_notes: str | None = None
    style_prompt: str | None = None
    negative_prompt: str | None = None
    default_backend: str | None = None
    default_model: str | None = None
    default_dimensions: dict[str, Any] | None = None
    style_lock: dict[str, Any] | None = None
    generation_budget: dict[str, Any] | None = None


class VNAssetPackResponse(BaseModel):
    """Serialized VN asset pack metadata."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    owner_user_id: int
    title: str
    primary_character_id: int
    cast: dict[str, int] | None = Field(default=None, exclude_if=lambda value: value is None)
    description: str | None = None
    status: str
    content_rating: str
    source_world_book_ids: list[int] = Field(default_factory=list)
    scenario_notes: str | None = None
    style_prompt: str | None = None
    negative_prompt: str | None = None
    default_backend: str | None = None
    default_model: str | None = None
    default_dimensions: dict[str, Any] | None = None
    style_lock: dict[str, Any] | None = None
    generation_budget: dict[str, Any] | None = None
    planned_output_count: int = Field(default=0, ge=0)
    created_at: str | None = None
    updated_at: str | None = None
    version: int
    deleted: bool


class VNAssetSlotCreate(BaseModel):
    """Request body for creating a VN asset slot."""

    model_config = ConfigDict(extra="forbid")

    asset_type: str = Field(..., min_length=1, max_length=100)
    slot_key: str = Field(..., min_length=1, max_length=300)
    labels: dict[str, Any] = Field(default_factory=dict)
    prompt_template: str | None = None
    negative_prompt_template: str | None = None
    variant_count: int = Field(
        default=1,
        strict=True,
        ge=0,
        le=DEFAULT_VN_ASSET_SLOT_VARIANT_LIMIT,
    )
    width: int | None = Field(default=None, ge=1)
    height: int | None = Field(default=None, ge=1)
    backend_override: str | None = None
    model_override: str | None = None
    seed_policy: dict[str, Any] | None = None
    requires_review: bool = True
    required_for_runtime: bool = True
    depends_on_slot_id: int | None = Field(default=None, ge=1)
    status: SlotStatus = "planned"
    last_error: str | None = None


class VNAssetSlotUpdate(BaseModel):
    """Request body for patching a VN asset slot."""

    model_config = ConfigDict(extra="forbid")

    asset_type: str | None = Field(default=None, min_length=1, max_length=100)
    slot_key: str | None = Field(default=None, min_length=1, max_length=300)
    labels: dict[str, Any] | None = None
    prompt_template: str | None = None
    negative_prompt_template: str | None = None
    variant_count: int | None = Field(
        default=None,
        strict=True,
        ge=0,
        le=DEFAULT_VN_ASSET_SLOT_VARIANT_LIMIT,
    )
    width: int | None = Field(default=None, ge=1)
    height: int | None = Field(default=None, ge=1)
    backend_override: str | None = None
    model_override: str | None = None
    seed_policy: dict[str, Any] | None = None
    requires_review: bool | None = None
    required_for_runtime: bool | None = None
    depends_on_slot_id: int | None = Field(default=None, ge=1)
    status: SlotStatus | None = None
    last_error: str | None = None


class VNAssetSlotResponse(BaseModel):
    """Serialized VN asset slot metadata."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    pack_id: int
    asset_type: str
    slot_key: str
    labels: dict[str, Any] = Field(default_factory=dict)
    prompt_template: str | None = None
    negative_prompt_template: str | None = None
    variant_count: int
    width: int | None = None
    height: int | None = None
    backend_override: str | None = None
    model_override: str | None = None
    seed_policy: dict[str, Any] | None = None
    requires_review: bool
    required_for_runtime: bool
    depends_on_slot_id: int | None = None
    status: str
    last_error: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class VNAssetItemResponse(BaseModel):
    """Serialized VN asset item metadata."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    pack_id: int
    slot_id: int
    variant_index: int
    file_artifact_id: str | None = None
    generated_file_id: int | None = None
    storage_ref: str | None = None
    mime_type: str | None = None
    width: int | None = None
    height: int | None = None
    bytes: int | None = None
    review_status: str
    preferred: bool
    source: str
    generation_job_id: str | None = None
    depth_kind: str | None = None
    parent_item_id: int | None = None
    has_alpha: bool | None = None
    crop_box: dict[str, Any] | None = None
    anchor: dict[str, float] | None = None
    scale_hint: float | None = None
    trim_status: str
    quality_flags: list[str] = Field(default_factory=list)
    created_at: str | None = None
    updated_at: str | None = None


class VNAssetReviewRequest(BaseModel):
    """Request body for item review transitions."""

    review_status: ReviewStatus
    preferred: bool | None = None


class VNAssetBulkReviewRequest(BaseModel):
    """Request body for applying one review transition to many items."""

    item_ids: list[int] = Field(..., min_length=1)
    review_status: ReviewStatus


class VNAssetGenerationRequest(BaseModel):
    """Request body for planning a generation batch."""

    slot_ids: list[int] = Field(default_factory=list)
    variant_count: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        le=DEFAULT_VN_ASSET_SLOT_VARIANT_LIMIT,
    )
    options: dict[str, Any] = Field(default_factory=dict)
    source_batch_id: int | None = Field(default=None, strict=True, ge=1)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=160)

    @field_validator("options")
    @classmethod
    def _require_top_level_plan_controls(cls, options: dict[str, Any]) -> dict[str, Any]:
        """Keep output selection and count in the typed admission fields."""
        reserved = sorted({"slot_ids", "variant_count"} & options.keys())
        if reserved:
            raise ValueError(f"Use top-level generation fields for {', '.join(reserved)}")
        return options


class VNAssetSlotPreflight(BaseModel):
    """API-process configuration check for an effective slot backend."""

    slot_id: int
    backend: str | None = None
    model: str | None = None
    status: Literal["configured", "missing_configuration", "unavailable", "unknown"]
    message: str | None = None


class VNAssetGenerationStorage(BaseModel):
    """Registered pack usage and advisory estimate for default generation."""

    registered_bytes: int | None = None
    approved_bytes: int | None = None
    estimated_output_bytes: int | None = None
    unknown_output_count: int = 0
    estimate_fits_quota: bool | None = None


class VNAssetGenerationPreflightResponse(BaseModel):
    """Advisory checks; local flags do not establish external worker health."""

    scope: Literal["api_process_configuration"] = "api_process_configuration"
    worker_health: Literal["unknown"] = "unknown"
    local_workers_enabled: bool
    warnings: list[str] = Field(default_factory=list)
    slots: list[VNAssetSlotPreflight] = Field(default_factory=list)
    storage: VNAssetGenerationStorage = Field(default_factory=VNAssetGenerationStorage)


class VNAssetGenerationStatusResponse(BaseModel):
    """Serialized VN asset generation batch status."""

    batch_id: int | None = None
    source_batch_id: int | None = None
    recipe_available: bool | None = None
    selected_slot_ids: list[int] = Field(default_factory=list)
    failed_slot_batch_ids: dict[int, int] = Field(default_factory=dict)
    failed_slot_recipe_available: dict[int, bool] = Field(default_factory=dict)
    job_batch_id: str | None = None
    status: str
    total_slots: int = 0
    total_variants: int = 0
    planned_count: int = 0
    enqueued_count: int = 0
    completed_count: int = 0
    failed_count: int = 0
    cancelled_count: int = 0
    enqueue_error: str | None = None


class VNAssetPromptPreviewRequest(BaseModel):
    """Request body for prompt preview rendering."""

    slot_id: int = Field(..., ge=1)
    variant_index: int = Field(default=0, ge=0)
    budgets: dict[str, StrictInt] | None = None


class VNAssetPromptPreviewResponse(BaseModel):
    """Rendered prompt preview and diagnostics."""

    prompt: str
    negative_prompt: str = ""
    omitted_source_counts: dict[str, int] = Field(default_factory=dict)
    token_estimates: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class VNAssetReadinessResponse(BaseModel):
    """Pack runtime readiness response."""

    ready: bool
    status: str
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class VNAssetManifestResponse(BaseModel):
    """Approved-only runtime asset manifest."""

    schema_version: str
    member_keys: list[str] | None = Field(default=None, exclude_if=lambda value: value is None)
    missing_required: list[dict[str, str]] | None = Field(default=None, exclude_if=lambda value: value is None)
    pack_id: int
    title: str
    primary_character_id: int
    content_rating: str
    assets: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)


class VNAssetCleanupRequest(BaseModel):
    """Request body for VN asset generated-file cleanup previews or execution."""

    dry_run: bool = True
    retention_only: StrictBool = False
    statuses: list[ReviewStatus] = Field(default_factory=lambda: ["rejected", "hidden"])
    item_statuses: list[ReviewStatus] | None = None
    item_ids: list[int] | None = None
    include_approved: bool = False
    confirmation_text: str | None = None
    confirmation_token: str | None = None
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=160)

    @property
    def effective_statuses(self) -> list[ReviewStatus]:
        """Return the status filter, including the legacy field override."""
        return self.item_statuses if self.item_statuses is not None else self.statuses


class VNAssetCleanupFile(BaseModel):
    """Pack item and generated-file identities for a cleanup operation."""

    item_id: int
    file_id: int


VNAssetCleanupStage = Literal["resolve_path", "unregister", "remove_item", "unlink"]


class VNAssetCleanupFailure(VNAssetCleanupFile):
    """The cleanup stage that failed for the specified file."""

    stage: VNAssetCleanupStage


class VNAssetCleanupResponse(BaseModel):
    """Cleanup result summary."""

    dry_run: bool
    removed_item_ids: list[int] = Field(default_factory=list)
    removed_file_count: int = 0
    files_would_delete: int = 0
    files_deleted: int = 0
    skipped_file_ids: list[int] = Field(default_factory=list)
    blocked_count: int = 0
    cleanup_blocked: list[dict[str, Any]] = Field(default_factory=list)
    reclaimed_bytes: int = 0
    candidate_item_ids: list[int] = Field(default_factory=list)
    retention_deferred: bool = False
    audit_id: int | None = None
    unregistered_file_ids: list[int] = Field(default_factory=list)
    unlinked_file_ids: list[int] = Field(default_factory=list)
    failed_step: VNAssetCleanupFailure | None = None


class VNAssetCleanupSelection(BaseModel):
    """Cleanup filters safe to show in history."""

    statuses: list[ReviewStatus]
    item_ids: list[int] | None
    include_approved: bool
    item_ids_truncated: bool = False


class VNAssetCleanupAuditEntry(BaseModel):
    """Last durable progress or terminal result for a confirmed cleanup."""

    id: int
    owner_user_id: int
    pack_id: int
    created_at: str
    updated_at: str
    status: Literal["in_progress", "completed", "partial_failure"]
    selection: VNAssetCleanupSelection | None
    result: VNAssetCleanupResponse | None
    active_file: VNAssetCleanupFile | None


class VNAssetCleanupHistoryResponse(BaseModel):
    """Owner-visible audit entries in descending receipt ID order."""

    entries: list[VNAssetCleanupAuditEntry]
    next_before_id: int | None = None


VNStorageScanSource = Literal["items", "registrations", "files"]


class VNAssetStorageFinding(BaseModel):
    """An owner-local discrepancy observed during a storage scan."""

    kind: Literal["missing_registration", "missing_bytes", "unreferenced_registration", "unregistered_bytes"]
    item_id: int
    pack_id: int | None = None
    generated_file_id: int | None = None
    storage_ref: str | None = None
    bytes: int | None = None


class VNAssetStorageOrphanReport(BaseModel):
    """One read-only batch of observations from the requested storage source."""

    source: VNStorageScanSource
    findings: list[VNAssetStorageFinding] = Field(default_factory=list)
    scanned_count: int = 0
    next_offset: int | None = None
    scan_deferred: bool = False


VALID_REVIEW_STATUSES = {
    ITEM_REVIEW_STATUS_APPROVED,
    ITEM_REVIEW_STATUS_DRAFT,
    ITEM_REVIEW_STATUS_REJECTED,
    ITEM_REVIEW_STATUS_HIDDEN,
}
