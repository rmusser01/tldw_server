# app/api/v1/schemas/skills_schemas.py
#
# Pydantic schemas for Skills API endpoints
#
# Imports
from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

# 3rd-party Libraries
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tldw_Server_API.app.api.v1.schemas.pagination import OffsetPaginationMeta
from tldw_Server_API.app.core.skill_bundle_format import (
    MAX_SKILL_MD_CHARACTERS,
    MAX_SUPPORTING_FILE_BYTES,
    MAX_SUPPORTING_FILES_COUNT,
    MAX_SUPPORTING_FILES_TOTAL_BYTES,
    SUPPORTING_FILE_NAME_PATTERN,
)

#
# Local Imports
#
#######################################################################################################################
#
# Constants

# Skill name validation: lowercase letters, numbers, and hyphens only
SKILL_NAME_PATTERN = re.compile(r'^[a-z][a-z0-9-]{0,63}$')
SkillContext = Literal["inline", "fork"]
SkillListSort = Literal["name", "context", "created_at", "last_modified"]
SkillListOrder = Literal["asc", "desc"]


def _default_offset_pagination_aliases(response):
    if response.has_more is None:
        response.has_more = response.pagination.has_more
    if response.next_offset is None:
        response.next_offset = response.pagination.next_offset
    return response


def _normalize_and_validate_skill_name(value: str) -> str:
    normalized = value.strip().lower()
    if not SKILL_NAME_PATTERN.match(normalized):
        raise ValueError(
            "Skill name must start with a letter, contain only lowercase letters, "
            "numbers, and hyphens, and be 1-64 characters long"
        )
    return normalized


def _validate_supporting_files(
    value: dict[str, str | None] | None,
    *,
    allow_deletes: bool,
) -> dict[str, str | None] | None:
    if value is None:
        return None

    non_null_count = 0
    total_bytes = 0
    for filename, content in value.items():
        # Validate filename format
        if not SUPPORTING_FILE_NAME_PATTERN.fullmatch(filename):
            raise ValueError(f"Invalid supporting file name: {filename}")
        # Don't allow SKILL.md as supporting file
        if filename.lower() == "skill.md":
            raise ValueError("SKILL.md cannot be a supporting file")

        if content is None:
            if allow_deletes:
                continue
            raise ValueError(f"Supporting file {filename} cannot be null")

        non_null_count += 1
        if non_null_count > MAX_SUPPORTING_FILES_COUNT:
            raise ValueError(
                f"Too many supporting files ({non_null_count}); maximum is {MAX_SUPPORTING_FILES_COUNT}"
            )
        # Limit individual content size
        file_bytes = len(content.encode("utf-8"))
        if file_bytes > MAX_SUPPORTING_FILE_BYTES:
            raise ValueError(f"Supporting file {filename} exceeds 500KB limit")
        total_bytes += file_bytes

    if total_bytes > MAX_SUPPORTING_FILES_TOTAL_BYTES:
        raise ValueError(
            f"Total supporting files size ({total_bytes} bytes) exceeds "
            f"{MAX_SUPPORTING_FILES_TOTAL_BYTES // (1024 * 1024)}MB limit"
        )
    return value


#######################################################################################################################
#
# Schemas:

class SkillFrontmatter(BaseModel):
    """Parsed frontmatter from SKILL.md file."""
    name: str | None = Field(None, description="Skill identifier (lowercase, hyphens, max 64 chars)")
    description: str | None = Field(None, max_length=1000, description="What the skill does")
    argument_hint: str | None = Field(None, max_length=100, description="Hint shown in UI (e.g., '[issue-number]')")
    disable_model_invocation: bool = Field(False, description="If true, only user can invoke (not auto-invoked by LLM)")
    user_invocable: bool = Field(True, description="If false, hidden from user UI (background knowledge only)")
    allowed_tools: list[str] | None = Field(None, description="Declared tool strings")
    model: str | None = Field(None, description="Override model for this skill")
    context: SkillContext = Field("inline", description="'inline' or 'fork' (fork runs in isolated subagent)")

    model_config = ConfigDict(extra='ignore')


class SkillRuntimeMetadata(BaseModel):
    """Read-only runtime declarations derived from skill metadata."""
    execution_mode: SkillContext = Field("inline", description="Declared execution context mode")
    test_run_may_call_model: bool = Field(
        False,
        description="Whether a non-dry user-triggered test run may call the configured model",
    )
    declares_tools: bool = Field(False, description="Whether the skill declares tool strings")
    declared_tool_count: int = Field(0, ge=0, description="Count of declared tool strings")
    model_override: str | None = Field(None, description="Declared model override")
    auto_invocation_enabled: bool = Field(
        True,
        description="Whether the skill can be advertised for model auto-invocation context",
    )


class SkillBase(BaseModel):
    """Base schema for skill data."""
    name: str = Field(..., min_length=1, max_length=64, description="Skill identifier")
    description: str | None = Field(None, max_length=1000, description="What the skill does")
    argument_hint: str | None = Field(None, max_length=100, description="Hint shown in UI")
    disable_model_invocation: bool = Field(False, description="If true, only user can invoke")
    user_invocable: bool = Field(True, description="If false, hidden from user UI")
    allowed_tools: list[str] | None = Field(None, description="Declared tool strings")
    model: str | None = Field(None, description="Override model for this skill")
    context: SkillContext = Field("inline", description="Execution context mode")
    runtime: SkillRuntimeMetadata = Field(
        default_factory=SkillRuntimeMetadata,
        description="Read-only runtime declarations derived from skill metadata",
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        return _normalize_and_validate_skill_name(value)


class SkillCreate(BaseModel):
    """Schema for creating a new skill."""
    name: str = Field(..., min_length=1, max_length=64, description="Skill identifier")
    content: str = Field(..., min_length=1, max_length=MAX_SKILL_MD_CHARACTERS, description="Full SKILL.md content with optional frontmatter")
    supporting_files: dict[str, str] | None = Field(
        None,
        description="Additional files (e.g., {'reference.md': '...content...'})"
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        return _normalize_and_validate_skill_name(value)

    @field_validator("supporting_files")
    @classmethod
    def validate_supporting_files(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        validated = _validate_supporting_files(
            value,
            allow_deletes=False,
        )
        return validated  # type: ignore[return-value]


class SkillUpdate(BaseModel):
    """Schema for updating an existing skill."""
    content: str | None = Field(None, min_length=1, max_length=MAX_SKILL_MD_CHARACTERS, description="Full SKILL.md content")
    supporting_files: dict[str, str | None] | None = Field(
        None,
        description="Additional files to update/add. Set value to None to remove a file."
    )

    @field_validator("supporting_files")
    @classmethod
    def validate_supporting_files(
        cls,
        value: dict[str, str | None] | None,
    ) -> dict[str, str | None] | None:
        return _validate_supporting_files(
            value,
            allow_deletes=True,
        )


class SkillResponse(SkillBase):
    """Schema for skill responses."""
    id: str = Field(..., description="UUID of the skill")
    content: str = Field(..., description="SKILL.md content (markdown body without frontmatter)")
    raw_content: str = Field(..., description="Complete SKILL.md source including frontmatter")
    supporting_files: dict[str, str] | None = Field(None, description="Additional files in the skill directory")
    directory_path: str = Field(..., description="Path to skill directory")
    created_at: datetime = Field(..., description="Timestamp of creation")
    last_modified: datetime = Field(..., description="Timestamp of last modification")
    version: int = Field(..., description="Version for optimistic locking")

    model_config = ConfigDict(from_attributes=True)


class SkillSummary(BaseModel):
    """Minimal skill info for listing."""
    name: str = Field(..., description="Skill identifier")
    description: str | None = Field(None, description="What the skill does")
    argument_hint: str | None = Field(None, description="Hint shown in UI")
    user_invocable: bool = Field(..., description="If false, hidden from user UI")
    disable_model_invocation: bool = Field(..., description="If true, only user can invoke")
    allowed_tools: list[str] | None = Field(None, description="Declared tool strings")
    model: str | None = Field(None, description="Declared model override")
    context: SkillContext = Field(..., description="Execution context mode")
    runtime: SkillRuntimeMetadata = Field(
        default_factory=SkillRuntimeMetadata,
        description="Read-only runtime declarations derived from skill metadata",
    )
    version: int = Field(..., description="Version for optimistic locking")

    model_config = ConfigDict(from_attributes=True)


class SkillTrashItem(SkillSummary):
    """A soft-deleted skill with truthful restore availability."""
    deleted_at: datetime = Field(..., description="When the skill was moved to Trash")
    restorable: bool = Field(..., description="Whether the archived bundle can be restored")
    restore_unavailable_reason: str | None = Field(
        None,
        description="User-safe reason restore is unavailable",
    )


class SkillTrashListResponse(BaseModel):
    """Paginated Skills Trash response."""
    skills: list[SkillTrashItem] = Field(..., description="Deleted skills")
    count: int = Field(..., ge=0, description="Number of skills in this response")
    total: int = Field(..., ge=0, description="Total number of deleted skills")
    limit: int = Field(..., ge=1, description="Pagination limit")
    offset: int = Field(..., ge=0, description="Pagination offset")
    has_more: bool | None = Field(default=None, description="Alias for pagination.has_more")
    next_offset: int | None = Field(default=None, ge=0, description="Alias for pagination.next_offset")
    pagination: OffsetPaginationMeta = Field(..., description="Canonical pagination metadata")

    @model_validator(mode="after")
    def _default_pagination_aliases(self) -> SkillTrashListResponse:
        return _default_offset_pagination_aliases(self)


class SkillBulkDeleteItem(BaseModel):
    """One skill selected for bulk deletion."""
    name: str = Field(..., min_length=1, max_length=64, description="Skill identifier")
    version: int | None = Field(
        None,
        ge=1,
        description="Optional optimistic-lock version from the selected row",
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        return _normalize_and_validate_skill_name(value)


class SkillBulkDeleteRequest(BaseModel):
    """Request to delete multiple selected skills."""
    skills: list[SkillBulkDeleteItem] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Selected skills to delete",
    )


class SkillBulkDeleteResponse(BaseModel):
    """Response for a successful bulk delete."""
    deleted: list[str] = Field(..., description="Names deleted in request order")
    count: int = Field(..., ge=0, description="Number of deleted skills")


class SkillsListResponse(BaseModel):
    """Response for listing skills."""
    skills: list[SkillSummary] = Field(..., description="List of skill summaries")
    count: int = Field(..., description="Number of skills in response")
    total: int = Field(..., description="Total number of skills")
    limit: int = Field(..., description="Pagination limit")
    offset: int = Field(..., description="Pagination offset")
    has_more: bool | None = Field(default=None, description="Alias for pagination.has_more")
    next_offset: int | None = Field(default=None, ge=0, description="Alias for pagination.next_offset")
    pagination: OffsetPaginationMeta = Field(..., description="Canonical pagination metadata")

    model_config = ConfigDict(from_attributes=True)

    @model_validator(mode="after")
    def _default_pagination_aliases(self):
        return _default_offset_pagination_aliases(self)


class SkillExecuteRequest(BaseModel):
    """Request to execute/preview a skill."""
    args: str | None = Field(None, max_length=10000, description="Arguments to pass to the skill")
    dry_run: bool = Field(
        False,
        description="Render the skill prompt without invoking model, fork, or tool execution",
    )


class SkillExecutionResult(BaseModel):
    """Result of skill execution."""
    skill_name: str = Field(..., description="Name of the executed skill")
    rendered_prompt: str = Field(..., description="Prompt with arguments substituted")
    allowed_tools: list[str] | None = Field(None, description="Declared tool strings")
    model_override: str | None = Field(None, description="Model override if specified")
    execution_mode: SkillContext = Field(..., description="How the skill was executed")
    fork_output: str | None = Field(None, description="Output from fork execution (if applicable)")
    dry_run: bool = Field(False, description="Whether the result came from a dry render")

    model_config = ConfigDict(from_attributes=True)


class SkillImportRequest(BaseModel):
    """Request to import a skill from text content."""
    name: str | None = Field(
        None,
        min_length=1,
        max_length=64,
        description="Optional skill name override (uses frontmatter name if omitted)",
    )
    content: str = Field(..., min_length=1, max_length=MAX_SKILL_MD_CHARACTERS, description="SKILL.md content")
    supporting_files: dict[str, str] | None = Field(None, description="Additional files")
    overwrite: bool = Field(False, description="If true, overwrite existing skill with same name")
    expected_version: int | None = Field(
        None,
        ge=1,
        description="Existing version confirmed by import preview",
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _normalize_and_validate_skill_name(value)

    @field_validator("supporting_files")
    @classmethod
    def validate_supporting_files(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        validated = _validate_supporting_files(
            value,
            allow_deletes=False,
        )
        return validated  # type: ignore[return-value]


class SkillImportPreviewRequest(BaseModel):
    """Request to preview a skill import from text content."""
    name: str | None = Field(
        None,
        min_length=1,
        max_length=64,
        description="Optional skill name override (uses frontmatter name if omitted)",
    )
    content: str = Field(..., min_length=1, max_length=MAX_SKILL_MD_CHARACTERS, description="SKILL.md content")
    supporting_files: dict[str, str] | None = Field(None, description="Additional files")


class SkillImportPreviewResponse(BaseModel):
    """Read-only preview of an import before it mutates stored skills."""
    valid: bool = Field(..., description="Whether the import can be submitted")
    errors: list[str] = Field(default_factory=list, description="Validation errors to fix before import")
    name: str | None = Field(None, description="Resolved skill name")
    description: str | None = Field(None, description="Parsed skill description")
    argument_hint: str | None = Field(None, description="Parsed argument hint")
    disable_model_invocation: bool | None = Field(None, description="Whether model invocation is disabled")
    user_invocable: bool | None = Field(None, description="Whether users can invoke the skill directly")
    allowed_tools: list[str] | None = Field(None, description="Parsed declared tool strings")
    model: str | None = Field(None, description="Parsed model override")
    context: SkillContext | None = Field(None, description="Parsed execution context")
    supporting_file_count: int = Field(0, description="Number of supporting files included in the import")
    conflict: bool = Field(False, description="Whether an active skill with this name already exists")
    can_overwrite: bool = Field(False, description="Whether overwrite can be offered for this preview")
    existing_version: int | None = Field(None, description="Existing skill version when a conflict exists")


class SkillContextPayload(BaseModel):
    """Skill context for injection into chat."""
    available_skills: list[SkillSummary] = Field(..., description="Skills available for invocation")
    context_text: str = Field(..., description="Formatted text for LLM context injection")

    model_config = ConfigDict(from_attributes=True)


#
# End of skills_schemas.py
#######################################################################################################################
