"""Server-only Claim Ledger inputs and review rules. Never deserialize these from artifact metadata."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict
from hashlib import sha256
from typing import Annotated, Any, Literal, TypeVar, cast, dataclass_transform
from uuid import UUID

from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass

from .study_output_models import ResearchStudySource

_STRICT = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)
_T = TypeVar("_T")
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Identifier = Annotated[str, Field(min_length=1, max_length=256, pattern=r"^[^\x00]+$")]
Positive = Annotated[int, Field(ge=1, le=2**63 - 1)]
Issues = Annotated[tuple[Annotated[str, Field(pattern=r"^[a-z0-9_]{1,64}$")], ...], Field(max_length=32)]


@dataclass_transform(frozen_default=True)
def strict_dataclass(*, kw_only: bool = False) -> Callable[[type[_T]], type[_T]]:
    """Frozen, strictly validated dataclass. CI type checks without Pydantic, so the marker says what it returns."""
    return cast(Callable[[type[_T]], type[_T]], dataclass(frozen=True, kw_only=kw_only, config=_STRICT))


class ReviewConflict(Exception):
    """The requested snapshot or operation is no longer applicable."""


class ReviewUnavailable(Exception):
    """Do not distinguish missing from inaccessible cards."""


class InvalidReview(ValueError):
    """A server finding or proposed transition violates the review contract."""


class CannotCheck(InvalidReview):
    """The saved table or its selected sources are outside what a recheck can take.

    The owner sees the code, so it is a fixed word and never holds text from a source.
    """

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def canonical(value: Any) -> str:
    """Stable encoding for replay fingerprints and private reference lists."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(text: str) -> str:
    """Digest exact text without normalizing whitespace, punctuation or units."""
    return sha256(text.encode()).hexdigest()


def require_uuid(value: str) -> None:
    """Reject ambiguous spellings of idempotency and completion identifiers."""
    try:
        if not isinstance(value, str) or str(UUID(value)) != value:
            raise InvalidReview("Expected a canonical UUID.")
    except ValueError as exc:
        raise InvalidReview("Expected a canonical UUID.") from exc


@strict_dataclass()
class Head:
    """A private snapshot of the native card and the ledger write precondition."""

    owner_id: str
    workspace_id: str
    artifact_id: str
    ledger_id: str
    version: Positive
    artifact_version_id: str
    content_digest: Digest
    source_revision: str | None
    revision: Annotated[int, Field(ge=0)]
    run_id: str | None

    @property
    def key(self) -> tuple[str, str, str, str]:
        """Full private parent key used in every child query."""
        return self.owner_id, self.workspace_id, self.artifact_id, self.ledger_id


@strict_dataclass()
class Source:
    """Fingerprint resolved from owner-visible Media before entering the ChaCha transaction."""

    source_id: Identifier
    association_version: Positive
    media_id: Positive
    media_uuid: Identifier
    document_revision: Identifier
    content_digest: Digest
    field: Literal["content", "summary"] = "content"
    source_type: Identifier = "media"

    def association(self) -> ResearchStudySource:
        """Use the existing selected-source lock and compare contract."""
        return ResearchStudySource(
            source_id=self.source_id,
            association_version=self.association_version,
            catalog_item_id=str(self.media_id),
            source_type=self.source_type,
        )


@strict_dataclass()
class Inputs:
    """Ordered dependencies including uncited documents and the verification policy."""

    sources: Annotated[tuple[Source, ...], Field(min_length=1, max_length=120)]
    policy_digest: Digest

    def __post_init__(self) -> None:
        if len({s.source_id for s in self.sources}) != len(self.sources):
            raise InvalidReview("Duplicate source association.")

    @property
    def manifest(self) -> str:
        """Canonical source references without copying any Media text."""
        return canonical([asdict(s) for s in self.sources])


@strict_dataclass()
class Passage:
    """Supporting passage verified against the pinned text by the server, in Unicode code points."""

    source_id: Identifier
    start: Annotated[int, Field(ge=0)]
    end: Positive
    passage_digest: Digest


@strict_dataclass()
class Finding:
    """One normalized whole-row assertion, or an explicit unchecked row."""

    unit_key: Identifier
    ordinal: Positive
    claim_id: Identifier | None
    assertion_digest: Digest
    context_digest: Digest
    status: Identifier
    evidence: Annotated[tuple[Passage, ...], Field(max_length=16)] = ()
    issues: Issues = ()


def table_rows(content: str) -> list[list[str]]:
    """Match the verifier and Studio viewer on unambiguous header and cell boundaries."""
    lines = [line.strip() for line in content.splitlines() if line.strip().startswith("|")]
    if len(lines) < 3 or not re.fullmatch(r"\|(?:\s*:?-{3,}:?\s*\|)+\s*", lines[1]):
        raise InvalidReview("Missing table header or body.")
    rows: list[list[str]] = []
    for line in lines:
        cells = [cell.strip() for cell in line.removeprefix("|").removesuffix("|").split("|")]
        if "\\|" in line or not all(cells) or (rows and len(cells) != len(rows[0])):
            raise InvalidReview("Ambiguous table cells.")
        rows.append(cells)
    return [rows[0], *rows[2:]]


def validate_client_table(content: str, client: dict) -> None:
    """Reject hidden/template data and structured representations of a different table."""
    data = client.get("data", {})
    if client.get("schemaVersion", 1) != 1 or client.get("templateId") or not isinstance(data, dict):
        raise ReviewUnavailable
    if "table" in data:
        try:
            headers, *rows = table_rows(content)
        except InvalidReview as exc:
            raise ReviewUnavailable from exc
        if data["table"] != {"headers": headers, "rows": rows}:
            raise ReviewUnavailable


@strict_dataclass()
class CheckedRun:
    """Internal boundary for a completed, verified Jobs attempt. This is never a request body."""

    base: Head
    operation_id: str
    job_uuid: str
    attempt_id: str
    completion_digest: Digest
    inputs: Inputs
    parser_version: Identifier
    verdict: Literal["grounded", "needs_revision", "failed"]
    expected_units: Positive
    findings: Annotated[tuple[Finding, ...], Field(min_length=1, max_length=120)]
    issues: Issues = ()

    def validate_table(self, content: str) -> None:
        """Only install an unambiguous complete mapping for the current whole-row verifier."""
        from ..Claims_Extraction.artifact_verification import _MAX_TEXT_CHARS_BY_ARTIFACT, _MAX_UNITS_BY_ARTIFACT
        from ..RAG.rag_service.types import VerificationStatus
        from .artifact_generation import _table_units

        for uid in (self.operation_id, self.job_uuid, self.attempt_id):
            require_uuid(uid)
        if (
            len(table_rows(content)) != self.expected_units + 1
            or len(self.findings) != self.expected_units
            or self.expected_units > _MAX_UNITS_BY_ARTIFACT["data_table"]
        ):
            raise InvalidReview("Incomplete table coverage.")
        units = _table_units(content)
        statuses = {status.value for status in VerificationStatus}
        sources = {s.source_id for s in self.inputs.sources}
        seen = set()
        for i, (unit, item) in enumerate(zip(units, self.findings, strict=True), 1):
            if (
                item.ordinal != i
                or item.unit_key != unit.unit_id
                or digest(unit.text) != item.assertion_digest
                or item.status not in statuses
                or item.claim_id in seen
                or (
                    not item.issues
                    and (not item.claim_id or len(unit.text) > _MAX_TEXT_CHARS_BY_ARTIFACT["data_table"])
                )
            ):
                raise InvalidReview("Unmapped or duplicate assertion.")
            if item.claim_id:
                seen.add(item.claim_id)
            if any(p.source_id not in sources or p.end <= p.start for p in item.evidence):
                raise InvalidReview("Unbound passage.")


def validate_transition(action: str, reason: str | None, prior: str, *, supported: bool) -> None:
    """Only a fresh, checked, supported pending occurrence may be approved."""
    if reason is not None and (not isinstance(reason, str) or len(reason) > 1000 or "\x00" in reason):
        raise InvalidReview("Invalid review reason.")
    if action == "reopen":
        if prior == "pending":
            raise InvalidReview("Already pending.")
        return
    if prior != "pending" or action not in ("approve", "flag", "reject"):
        raise InvalidReview("Invalid review transition.")
    if action == "flag" and not (reason or "").strip():
        raise InvalidReview("A flag requires a reason.")
    if action == "approve" and not supported:
        raise InvalidReview("Approval requires current, verified passage support.")
