"""Strict commands for private workspace comparisons. The server supplies the owner, model settings and evidence."""

from __future__ import annotations

import json
from typing import Annotated, Any

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
)

from tldw_Server_API.app.api.v1.schemas.workspace_claim_ledger import CanonicalID, Revision
from tldw_Server_API.app.core.Research_Workspace.claim_ledger import Digest, Identifier
from tldw_Server_API.app.core.Research_Workspace.comparison_evidence import MAX_SOURCES
from tldw_Server_API.app.core.Research_Workspace.structured_drafts import WORDS, Edit, Question

_STRICT = ConfigDict(extra="forbid", strict=True)
_EDIT: TypeAdapter[Edit] = TypeAdapter(Annotated[Edit, Field(discriminator="kind")])


def _edit(value: Any) -> Edit:
    """Read an edit as JSON, because its strict tuples refuse a parsed list."""
    try:
        edit: Edit = _EDIT.validate_json(json.dumps(value))
    except ValidationError:
        raise ValueError("Unknown or incomplete edit.") from None
    return edit


class Selection(BaseModel):
    """Sources in the order the owner chose them."""

    model_config = _STRICT
    source_ids: list[Identifier] = Field(min_length=1, max_length=MAX_SOURCES)


class Target(BaseModel):
    """The version a new run may replace."""

    model_config = _STRICT
    comparison_id: CanonicalID
    expected_revision: Revision


_Stated = Annotated[str, Field(max_length=200, pattern=WORDS), AfterValidator(lambda value: " ".join(value.split()))]


class ComparisonScope(BaseModel):
    """What the owner already fixes about the answer. Leave out what is open."""

    model_config = _STRICT
    population: _Stated | None = None
    setting: _Stated | None = None
    period: _Stated | None = None
    comparator: _Stated | None = None
    measure: _Stated | None = None
    unit: _Stated | None = None
    denominator: _Stated | None = None
    definition: _Stated | None = None
    method: _Stated | None = None


class Submission(Selection):
    """One question about exactly the selection that was previewed."""

    question: Question
    scope: ComparisonScope = Field(default_factory=ComparisonScope)
    selection_fingerprint: Digest
    operation_id: CanonicalID
    target: Target | None = None


class Correction(BaseModel):
    """One reviewer edit of the revision the owner saw."""

    model_config = _STRICT
    expected_revision: Revision
    edit: Annotated[Edit, BeforeValidator(_edit)]
