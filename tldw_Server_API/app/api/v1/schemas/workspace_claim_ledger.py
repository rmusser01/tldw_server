"""Strict commands for owner-only Studio Claim Ledger actions."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tldw_Server_API.app.core.Workspaces.claim_worksheet import WorksheetFormat

CanonicalID = Annotated[str, Field(pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")]
Revision = Annotated[int, Field(ge=0, le=2**63 - 1)]


class WorksheetQuery(BaseModel):
    """An explicit output format pinned to the displayed native review snapshot."""

    model_config = ConfigDict(extra="forbid")
    format: WorksheetFormat
    ledger_id: CanonicalID
    run_id: CanonicalID
    artifact_version_id: str = Field(min_length=1, max_length=512)
    expected_ledger_revision: Revision


class Enrollment(BaseModel):
    """An explicit handshake for one saved Studio version."""

    model_config = ConfigDict(extra="forbid", strict=True)
    artifact_version_id: str = Field(min_length=1, max_length=512)


class Command(Enrollment):
    """The owner and timestamps are always supplied by the server."""

    ledger_id: CanonicalID
    run_id: CanonicalID | None
    expected_ledger_revision: Revision
    operation_id: CanonicalID


class Decision(Command):
    """A single optimistic transition on a checked occurrence."""

    run_id: CanonicalID
    action: Literal["approve", "reject", "flag", "reopen"]
    expected_review_version: Revision
    reason: str | None = Field(default=None, max_length=1000)


class Recheck(Command):
    """Bootstrap a full check or replace named occurrences on the same version."""

    scope: Literal["full", "targeted"]
    occurrence_ids: list[CanonicalID] = Field(default_factory=list, max_length=120)

    @model_validator(mode="after")
    def validate_scope(self) -> Self:
        if (self.scope == "targeted") != bool(self.occurrence_ids) or (self.occurrence_ids and not self.run_id):
            raise ValueError("Choose a full check or at least one occurrence from the current run.")
        if len(set(self.occurrence_ids)) != len(self.occurrence_ids):
            raise ValueError("Duplicate occurrence.")
        return self
