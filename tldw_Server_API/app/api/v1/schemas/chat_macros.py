"""Pydantic schemas for Chat Macros API endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MacroRunMode = Literal["background"]


class ChatMacroSummary(BaseModel):
    """Catalog metadata for one chat macro."""

    name: str
    command: str
    description: str | None = None
    enabled: bool
    source: Literal["builtin", "user"]
    immutable: bool
    digest: str
    builtin_version: int | None = None
    schema_version: int
    validation_status: Literal["valid"] = "valid"
    validation_error: str | None = None


class ChatMacroListResponse(BaseModel):
    """Pageless response containing all available chat macros."""

    macros: list[ChatMacroSummary]
    count: int = Field(ge=0)


class ChatMacroDetail(BaseModel):
    """Full macro definition and editable source content."""

    summary: ChatMacroSummary
    definition: dict[str, Any]
    raw: str
    supporting_files: dict[str, str] = Field(default_factory=dict)


class ChatMacroCreateRequest(BaseModel):
    """Request to persist a user-defined macro."""

    name: str = Field(min_length=1, max_length=64)
    raw: str = Field(min_length=1, max_length=500_000)
    supporting_files: dict[str, str] | None = None


class ChatMacroUpdateRequest(BaseModel):
    """Request to replace a macro definition or change its enabled state."""

    raw: str | None = Field(default=None, min_length=1, max_length=500_000)
    supporting_files: dict[str, str] | None = None
    enabled: bool | None = None

    @model_validator(mode="after")
    def _requires_update_body(self) -> ChatMacroUpdateRequest:
        """Require a source or enabled-state change and reject orphaned files."""
        if self.raw is None and self.enabled is None:
            raise ValueError("raw or enabled is required")
        if self.raw is None and self.supporting_files is not None:
            raise ValueError("supporting_files requires raw")
        return self


class ChatMacroValidateRequest(BaseModel):
    """Macro source submitted for validation only."""

    raw: str = Field(min_length=1, max_length=500_000)


class ChatMacroValidateResponse(BaseModel):
    """Validation result with a parsed definition or bounded error."""

    valid: bool
    macro: dict[str, Any] | None = None
    error: str | None = None


class ChatMacroSettingsRequest(BaseModel):
    """User-level macro settings to validate and persist."""

    settings: dict[str, Any] = Field(default_factory=dict)


class ChatMacroOutputProfilesRequest(BaseModel):
    """Replace the user's output profiles without replacing unrelated settings."""

    model_config = ConfigDict(extra="forbid")
    output_profiles: dict[str, dict[str, Any]]


class ChatMacroSettingsResponse(BaseModel):
    """Normalized user-level macro settings."""

    settings: dict[str, Any]


class ChatMacroCloneRequest(BaseModel):
    """Requested identity for a mutable clone of a built-in macro."""

    name: str = Field(min_length=1, max_length=64)
    command: str | None = Field(default=None, min_length=1, max_length=64)


class ChatMacroRunRequest(BaseModel):
    """Request to dispatch a macro with structured arguments and context."""

    macro_name: str = Field(min_length=1, max_length=64)
    args: dict[str, Any] = Field(default_factory=dict)
    mode: MacroRunMode = "background"
    surface: str | None = Field(default=None, max_length=64)
    conversation_id: str | None = Field(default=None, max_length=128)
    workspace_id: str | None = Field(default=None, max_length=128)
    acp_session_id: str | None = Field(default=None, max_length=128)
    output_profile: str | None = Field(default=None, max_length=128)
    context_snapshot: dict[str, Any] | None = None
    model_selection: dict[str, Any] | None = None


class ChatMacroRunResponse(BaseModel):
    """Accepted macro run identity and initial status."""

    run_id: str
    status: str
    detail_url: str
    job_id: str | None = None


class ChatMacroRunRecordResponse(BaseModel):
    """Durable macro run state exposed through the API."""

    run_id: str
    macro_name: str
    macro_command: str
    macro_source: str | None = None
    macro_version: int | None = None
    macro_digest: str | None = None
    normalized_args: dict[str, Any]
    status: str
    surface: str | None = None
    conversation_id: str | None = None
    workspace_id: str | None = None
    acp_session_id: str | None = None
    job_id: str | None = None
    output_profile: str | None = None
    status_message_id: str | None = None
    final_message_id: str | None = None
    final_output: str | None = None
    final_output_format: str | None = None
    final_post_status: str | None = None
    cancel_requested_at: str | None = None
    error_code: str | None = None
    error: str | None = None
    created_at: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    updated_at: str | None = None

    model_config = ConfigDict(from_attributes=True)


class ChatMacroBranchActiveOperationSummary(BaseModel):
    """Sanitized status of the active or most recent linked ACP operation."""

    model_config = ConfigDict(extra="forbid")

    operation_id: str
    kind: Literal["create", "prompt", "reopen", "stop"]
    state: Literal["pending", "completed", "recovery_required"]
    runtime_state: Literal["not_created", "creating", "active", "stopping", "stopped", "unknown"]
    generation: int = Field(ge=0)
    updated_at: str | None = None


class ChatMacroBranchSummary(BaseModel):
    """Public status and output for one macro branch."""

    branch_id: str
    step_id: str
    label: str | None = None
    output_name: str | None = None
    status: str
    attempt_count: int = Field(ge=0)
    output: str | None = None
    retained: bool = False
    error_code: str | None = None
    error: str | None = None
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    execution_strategy: str | None = None
    fallback_reason: str | None = None
    retention_intent: bool | None = None
    retention_source: str | None = None
    acp_child_session_id: str | None = None
    acp_root_session_id: str | None = None
    acp_latest_session_id: str | None = None
    acp_generation: int = Field(default=0, ge=0)
    acp_history_revision: int = Field(default=0, ge=0)
    acp_history_status: Literal["none", "saved", "expired", "unavailable"] = "none"
    acp_runtime_status: Literal["not_created", "creating", "active", "stopping", "stopped", "unknown"] = "not_created"
    acp_history_expires_at: str | None = None
    acp_active_receipt_id: str | None = None
    acp_cleanup_receipt_id: str | None = None
    lifecycle_state: Literal["saved", "active", "expired", "cleanup_pending", "recovery_required", "none"] = "none"
    replay_eligible: bool = False
    permitted_actions: list[str] = Field(default_factory=list)
    restore_boundary: Literal["history_only"] | None = None
    active_operation: ChatMacroBranchActiveOperationSummary | None = None


class ChatMacroOpenACPBranchRequest(BaseModel):
    """Request to open or converge a retained macro branch in an interactive ACP session."""

    model_config = ConfigDict(extra="forbid", strict=True)

    idempotency_key: str = Field(min_length=1, max_length=128)
    expected_generation: int = Field(ge=0)
    expected_history_revision: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_idempotency_key(self) -> ChatMacroOpenACPBranchRequest:
        if (
            self.idempotency_key != self.idempotency_key.strip()
            or not self.idempotency_key
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in self.idempotency_key)
        ):
            raise ValueError("idempotency_key must be non-empty without leading/trailing whitespace or control characters")
        return self


class ChatMacroOpenACPBranchResponse(BaseModel):
    """Ready or pending response for a governed ACP branch restore operation."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ready", "pending"]
    operation_id: str
    run_id: str
    branch_id: str
    session_id: str | None = None
    generation: int = Field(ge=1)
    history_revision: int = Field(ge=0)
    poll_url: str
    restore_boundary: Literal["history_only"] = "history_only"


class ChatMacroRunDetailResponse(BaseModel):
    """Macro run record together with its branch summaries."""

    run: ChatMacroRunRecordResponse
    branches: list[ChatMacroBranchSummary] = Field(default_factory=list)


class ChatMacroCancelResponse(BaseModel):
    """State returned after requesting macro run cancellation."""

    run_id: str
    status: str
    cancel_requested_at: str | None = None
