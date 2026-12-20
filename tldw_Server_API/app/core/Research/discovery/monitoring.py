"""Bounded, read-only academic discovery for a single provider and UTC day range."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import TYPE_CHECKING, Any, Literal, Self

from cryptography.fernet import Fernet, InvalidToken
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .identity import normalize_and_merge_records
from .models import DiscoveryResult

if TYPE_CHECKING:
    from .router import ResearchSourceRouter


@dataclass(frozen=True)
class MonitoringCapabilities:
    """Describe a provider's calendar and exact filters without network access."""

    date_field: Literal["publication_date", "submittedDate"]
    filters: tuple[str, ...]


MONITORING_CAPABILITIES = {
    "openalex": MonitoringCapabilities("publication_date", ("orcid", "issn")),
    "arxiv": MonitoringCapabilities("submittedDate", ("category",)),
}


class MonitoringQuery(BaseModel):
    """Immutable criteria for a single provider. Both UTC dates are inclusive."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    provider: Literal["openalex", "arxiv"]
    text: str = Field(min_length=1, max_length=256, pattern=r"^[\p{L}\p{N}\p{M} .,+/'()-]+$")
    start: date
    end: date
    page_size: int = Field(default=50, strict=True, ge=1, le=100)
    orcid: str | None = None
    issn: str | None = None
    category: str | None = Field(default=None, pattern=r"^[A-Za-z][A-Za-z0-9-]{0,24}(\.[A-Za-z]{2})?$")

    @property
    def capabilities(self) -> MonitoringCapabilities:
        """Return the contract used for validating requested filters."""
        return MONITORING_CAPABILITIES[self.provider]

    @field_validator("start", "end", mode="before")
    @classmethod
    def calendar_date(cls, value: object) -> date:
        """Reject timestamps and epoch numbers in an inclusive calendar window."""
        if type(value) is date:
            return value
        if isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            return date.fromisoformat(value)
        raise ValueError("invalid_calendar_date")

    @field_validator("orcid")
    @classmethod
    def normalize_orcid(cls, value: str | None) -> str | None:
        """Canonicalize an ORCID iD and validate its MOD 11-2 check digit."""
        if value is None:
            return None
        value = value.removeprefix("https://orcid.org/")
        if "-" in value and not re.fullmatch(r"(?:[0-9]{4}-){3}[0-9]{3}[0-9Xx]", value):
            raise ValueError("invalid_orcid")
        digits = value.replace("-", "").upper()
        if not re.fullmatch(r"[0-9]{15}[0-9X]", digits):
            raise ValueError("invalid_orcid")
        total = 0
        for digit in digits[:-1]:
            total = (total + int(digit)) * 2
        if digits[-1] != "0123456789X"[(12 - total % 11) % 11]:
            raise ValueError("invalid_orcid")
        return "-".join(digits[i : i + 4] for i in range(0, 16, 4))

    @field_validator("issn")
    @classmethod
    def normalize_issn(cls, value: str | None) -> str | None:
        """Validate the ISSN MOD 11 check digit before provider dispatch."""
        if value is None:
            return None
        digits = value.replace("-", "").upper()
        if not re.fullmatch(r"[0-9]{4}-?[0-9]{3}[0-9Xx]", value):
            raise ValueError("invalid_issn")
        total = sum((8 - i) * int(digit) for i, digit in enumerate(digits[:-1]))
        if digits[-1] != "0123456789X"[-total % 11]:
            raise ValueError("invalid_issn")
        return digits[:4] + "-" + digits[4:]

    @model_validator(mode="after")
    def validate_scope(self) -> Self:
        """Reject broadening by unsupported filters, empty topics or unbounded dates."""
        if not any(c.isalnum() for c in self.text):
            raise ValueError("missing_topic")
        if not 0 <= (self.end - self.start).days < 31:
            raise ValueError("invalid_monitoring_window")
        for name in ("orcid", "issn", "category"):
            if getattr(self, name) is not None and name not in self.capabilities.filters:
                raise ValueError(f"{self.provider}_unsupported_filter")

        return self


@dataclass(frozen=True)
class ProviderPage:
    """Validated transport records before identity merging."""

    records: list[dict[str, Any]]
    total: int
    identities: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class MonitoringPage:
    """Only complete permits the caller to advance the completed-window watermark."""

    status: str
    continuation: str | None = field(default=None, repr=False)
    results: tuple[DiscoveryResult, ...] = ()
    identities: dict[str, str] = field(default_factory=dict)
    retry_after: str | None = None


@dataclass(frozen=True)
class _Position:
    """Progress inside one slice, with the rest of the original interval still due."""

    start: date
    end: date
    offset: int = 0
    total: int | None = None
    previous: tuple[str, ...] = ()
    confirmed: tuple[str, ...] = ()


class DiscoveryMonitor:
    """Run one page per call, without snapshot, OA, ingestion or scheduling side effects."""

    def __init__(self, router: ResearchSourceRouter, key: bytes) -> None:
        """Use a caller-managed stable Fernet key shared by authorized workers."""
        self._router = router
        self._tokens = Fernet(key)

    def _resume(self, token: str, binding: str) -> _Position:
        """Authenticate the opaque progress before consulting any provider."""
        if len(token) > 5120 or not re.fullmatch(r"[A-Za-z0-9_-]+={0,2}", token):
            raise ValueError("invalid_continuation")
        try:
            raw = self._tokens.decrypt(token.encode("ascii"), ttl=86400)
            scope, start, end, offset, total, previous, ids = json.loads(raw)
            if scope != binding:
                raise ValueError("wrong_scope")
            return _Position(date.fromisoformat(start), date.fromisoformat(end), offset, total, tuple(previous), tuple(ids))
        except (InvalidToken, ValueError, TypeError):
            raise ValueError("invalid_continuation") from None

    async def page(self, owner: str, query: MonitoringQuery, continuation: str | None = None) -> MonitoringPage:
        """Read one fixed window slice. Retry failures with the unchanged input token."""
        if not owner.strip():
            raise ValueError("owner_required")
        binding = hashlib.sha256(json.dumps(["radar-v1", owner, query.model_dump_json()]).encode()).hexdigest()
        pos = self._resume(continuation, binding) if continuation is not None else _Position(query.start, query.end)
        window = query.model_copy(update={"start": pos.start, "end": pos.end})
        page = await self._router.monitor_page(window, pos.offset)
        if isinstance(page, MonitoringPage):
            return MonitoringPage(page.status, continuation, retry_after=page.retry_after)
        count = len(page.records)
        if pos.total is not None and page.total != pos.total:
            return MonitoringPage("incomplete", continuation)
        if count != min(query.page_size, page.total - pos.offset):
            return MonitoringPage("incomplete", continuation)
        # Basic paging is bounded at 10k. Split dense intervals before emitting any hits.
        if page.total > (10_000 // query.page_size * query.page_size):
            if pos.start == pos.end:
                return MonitoringPage("overflow", continuation)
            midpoint = pos.start + timedelta(days=(pos.end - pos.start).days // 2)
            return self._more(binding, _Position(pos.start, midpoint, confirmed=pos.confirmed))

        ids = tuple(sorted(set(pos.confirmed).union(page.identities)))
        expected = int(bool(query.orcid)) + int(bool(query.issn))
        if len(ids) > expected:
            return MonitoringPage("ambiguous_identity", continuation)
        if expected and count and len(page.identities) < expected:
            return MonitoringPage("unresolved_identity", continuation)
        # Check provider IDs before DOI merging. Distinct provider works may share a DOI.
        # Bound the token to one page of compact fingerprints, even for long IDs.
        fingerprints = set()
        for record in page.records:
            if query.provider == "arxiv":
                identifier = re.sub(r"v[0-9]+$", "", record["arxiv_id"])
            else:
                identifier = record["provider_ids"]["openalex_id"].removeprefix("https://openalex.org/")
            fingerprints.add(hashlib.sha256(identifier.encode()).hexdigest()[:24])
        if len(fingerprints) != count or not fingerprints.isdisjoint(pos.previous):
            return MonitoringPage("stalled", continuation)
        results = tuple(normalize_and_merge_records(page.records, catalog_version=self._router.catalog_version))
        if pos.offset + count < page.total:
            next_pos = _Position(pos.start, pos.end, pos.offset + count, page.total, tuple(sorted(fingerprints)), ids)
        elif pos.end < query.end:
            next_pos = _Position(pos.end + timedelta(days=1), query.end, confirmed=ids)
        elif len(ids) < expected:
            return MonitoringPage("unresolved_identity", continuation)
        else:
            return MonitoringPage("complete", results=results, identities=page.identities)
        return self._more(binding, next_pos, results, page.identities)

    def _more(
        self,
        binding: str,
        pos: _Position,
        results: tuple[DiscoveryResult, ...] = (),
        identities: dict[str, str] | None = None,
    ) -> MonitoringPage:
        """Seal the next numeric position without preserving provider URLs or secrets."""
        data = [binding, pos.start.isoformat(), pos.end.isoformat(), pos.offset, pos.total, pos.previous, pos.confirmed]
        token = self._tokens.encrypt(json.dumps(data).encode()).decode("ascii")
        return MonitoringPage("more", token, results, identities or {})
