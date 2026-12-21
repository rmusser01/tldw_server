"""Versioned RPG workspace estimates. Provider billing and admission remain separate."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .errors import RPGValidationError

Kind = Literal["narration", "extraction", "imagery", "voice"]
Rate = Annotated[int, Field(ge=0, le=1_000_000)]
ModelName = Annotated[str, StringConstraints(strip_whitespace=True, max_length=200)]


class _Strict(BaseModel):
    """Only explicitly declared fields are writable."""

    model_config = ConfigDict(extra="forbid", strict=True)


class Rates(_Strict):
    """Owner estimates in US cents per workspace request."""

    narration: Rate = 0
    extraction: Rate = 0
    imagery: Rate = 0
    voice: Rate = 0


class GenerationConfig(_Strict):
    """Defaults apply only to this campaign. Linked narration retains the chat model."""

    budget_cents: int | None = Field(default=None, ge=0, le=1_000_000_000)
    rates: Rates = Field(default_factory=Rates)
    image_backend: ModelName = ""
    extraction_model: ModelName = ""
    speech_model: ModelName = Field(default="kokoro", min_length=1)
    transcription_model: ModelName = ""


class GenerationRequest(_Strict):
    """A reservation cannot supply a price or a replacement counter."""

    kind: Kind
    model: str = Field(min_length=1, max_length=512, pattern=r"\S")


class Usage(_Strict):
    """Lifetime totals, retaining the price at the time of each reservation."""

    requests: int = 0
    estimated_cents: int = 0
    last_model: str = ""


class GenerationState(_Strict):
    """Persisted under the existing versioned campaign settings."""

    config: GenerationConfig = Field(default_factory=GenerationConfig)
    usage: dict[Kind, Usage] = Field(default_factory=dict)

    def reserve(self, request: GenerationRequest) -> None:
        """Admit zero-cost calls even when the remaining estimated allowance is zero."""
        rate = self.config.rates.model_dump()[request.kind]
        spent = sum(row.estimated_cents for row in self.usage.values())
        limit = self.config.budget_cents
        if rate and limit is not None and spent + rate > limit:
            raise RPGValidationError("campaign_budget_exceeded")
        row = self.usage.setdefault(request.kind, Usage())
        row.requests += 1
        row.last_model = request.model.strip()
        row.estimated_cents += rate
