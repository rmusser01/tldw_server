"""Closed input records for a personal Notes deletion decision."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Identifier = Annotated[str, Field(min_length=1, max_length=192, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:@/-]*$")]
SequenceNumber = Annotated[int, Field(ge=1, le=2**63 - 1)]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class PurgeScope(_Record):
    authority_id: Identifier
    owner_id: Identifier
    dataset_id: Identifier
    dataset_generation: Identifier


class PurgeHead(_Record):
    server_cursor: SequenceNumber
    object_revision: SequenceNumber
    object_hash: Annotated[str, Field(min_length=1, max_length=128)]


class PurgeItem(_Record):
    note_id: Identifier
    incarnation_id: Identifier
    expected_head: PurgeHead
    include_active_copies: bool


class PurgePreview(_Record):
    scope: PurgeScope
    origin_device_id: Identifier
    items: Annotated[list[PurgeItem], Field(min_length=1, max_length=100)]


class PurgeCommit(_Record):
    dataset_id: Identifier
    device_id: Identifier
    plan_id: Identifier
    consent_id: Identifier
    confirmed: bool = False


class PurgeAcknowledgment(_Record):
    scope: PurgeScope
    device_id: Identifier
    device_incarnation: Identifier
    purge_id: Identifier
    barrier_sequence: SequenceNumber
    result: Literal["owner_applied"]
