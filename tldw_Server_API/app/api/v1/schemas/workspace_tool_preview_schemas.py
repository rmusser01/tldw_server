"""Wire contracts for the unmounted Workspace tool preview adapter."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class WorkspaceToolPreviewRequest(BaseModel):
    """Select an owned saved conversation and an optional hypothetical restriction."""

    model_config = ConfigDict(extra="forbid", strict=True)

    conversation_id: Annotated[str, Field(min_length=1, max_length=255)]
    candidate_profile_id: Annotated[int, Field(ge=1, le=2**31 - 1)] | None = None

    @field_validator("conversation_id")
    @classmethod
    def _exact_conversation_id(cls, value: str) -> str:
        if value != value.strip() or not value.isprintable():
            raise ValueError("Expected a printable conversation ID without surrounding whitespace")
        return value


class WorkspaceToolPreviewItem(BaseModel):
    """Redacted posture, never an authorization to run the tool."""

    model_config = ConfigDict(extra="forbid", strict=True)

    name: str
    disposition: Literal["conditional", "deny"]
    max_calls_per_turn: Annotated[int, Field(ge=1)] | None
    requires_confirmation: bool


class WorkspaceToolPreviewResponse(BaseModel):
    """A successful observation may contain no visible tools."""

    tools: list[WorkspaceToolPreviewItem]
