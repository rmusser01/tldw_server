"""Request and response envelopes for ordinary personal collection edits."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class _CollectionBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    record: dict[str, Any]


class CreatePersonalCollection(_CollectionBody):
    creation_id: str | None = Field(default=None, min_length=36, max_length=36)


class UpdatePersonalCollection(_CollectionBody):
    expected_revision: int = Field(ge=1, le=2**63 - 1)


class PersonalCollection(BaseModel):
    id: str
    revision: int
    record: dict[str, Any]


class PersonalCollectionPage(BaseModel):
    items: list[PersonalCollection]
    total: int
