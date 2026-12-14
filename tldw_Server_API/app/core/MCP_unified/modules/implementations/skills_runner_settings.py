"""Strict operator configuration for the model-only Skills runner."""

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SkillsRunnerSettings(BaseModel):
    """Fixed selectors and resource ceilings, never supplied by a tool caller."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", hide_input_in_errors=True)

    provider: str = Field(repr=False)
    model: str = Field(repr=False)
    max_prompt_chars: int = Field(default=32_000, ge=1, le=100_000)
    max_prompt_bytes: int = Field(default=128_000, ge=1, le=400_000)
    max_output_tokens: int = Field(default=4_096, ge=1, le=8_192)
    max_output_chars: int = Field(default=20_000, ge=1, le=100_000)
    max_output_bytes: int = Field(default=80_000, ge=1, le=400_000)
    max_provider_response_bytes: int = Field(default=1_000_000, ge=1, le=2_000_000)
    snapshot_timeout_seconds: int = Field(default=5, ge=1, le=15)
    run_timeout_seconds: int = Field(default=60, ge=1, le=120)
    cancellation_cleanup_seconds: int = Field(default=5, ge=1, le=15)

    @field_validator("provider", "model")
    @classmethod
    def _nonblank_selector(cls, value: str) -> str:
        """Match ModelCompletionPortSettings without normalizing the selector."""
        if not value.strip():
            raise ValueError("expected a nonblank selector")
        return value
