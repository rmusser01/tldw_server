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
    cites: str | None = Field(default=None, pattern=r"^W[0-9]{1,20}$")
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
        if self.cites and (self.provider != "openalex" or self.orcid or self.issn or self.category):
            raise ValueError("invalid_citation_query")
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
    skipped: int = 0


@dataclass(frozen=True)
class MonitoringPage:
    """Expose merged preview results and one observation per accepted provider row.

    A split request emits no rows. Only complete allows a window checkpoint.
    Restart reads the same dates again in a smaller slice, keeping every earlier slice.
    """

    status: str
    continuation: str | None = field(default=None, repr=False)
    results: tuple[DiscoveryResult, ...] = ()
    identities: dict[str, str] = field(default_factory=dict)
    retry_after: str | None = None
    observations: tuple[DiscoveryResult, ...] = ()
    record_count: int = 0
    skipped: int = 0
    restart: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class _Position:
    """Progress inside one slice, with the rest of the original interval still due."""

    start: date
    end: date
    offset: int = 0
    total: int | None = None
    previous: tuple[str, ...] = ()
    confirmed: tuple[str, ...] = ()


def _identity_kinds(ids: tuple[str, ...]) -> str:
    """Return the sorted author and source prefixes, rejecting malformed IDs."""
    if any(not isinstance(key, str) or not re.fullmatch(r"[AS][0-9]{1,20}", key) for key in ids):
        raise ValueError("invalid_confirmed_ids")
    return "".join(sorted(key[0] for key in ids))


def _record_fingerprint(provider: str, record: dict[str, Any]) -> str:
    """Detect overlapping provider works even if a revision changed between pages."""
    if provider == "arxiv":
        revision = record["provider_ids"]["arxiv_id"]
        if not re.search(r"v[1-9][0-9]*$", revision) or revision != record["arxiv_id"]:
            raise ValueError("invalid_arxiv_revision")
        identifier = revision.rsplit("v", 1)[0].lower()
    else:
        identifier = record["provider_ids"]["openalex_id"].removeprefix("https://openalex.org/")
        if not re.fullmatch(r"W[0-9]+", identifier):
            raise ValueError("invalid_openalex_id")
    return hashlib.sha256(identifier.encode()).hexdigest()[:24]


def _normalizes(record: dict[str, Any], version: str) -> bool:
    """Find the single record whose links or metadata cannot be parsed."""
    try:
        normalize_and_merge_records([record], version)
    except (KeyError, TypeError, ValueError):
        return False
    return True


class DiscoveryMonitor:
    """Run one page per call, without snapshot, OA, ingestion or scheduling side effects."""

    def __init__(self, router: ResearchSourceRouter, key: bytes) -> None:
        """Use a caller-managed stable Fernet key shared by authorized workers."""
        self._router = router
        self._tokens = Fernet(key)

    def _resume(self, token: str, binding: str, *, durable: bool) -> _Position:
        """Authenticate the opaque progress before consulting any provider."""
        if not isinstance(token, str) or len(token) > 5120 or not re.fullmatch(r"[A-Za-z0-9_-]+={0,2}", token):
            raise ValueError("invalid_continuation")
        try:
            raw = self._tokens.decrypt(token.encode("ascii"), ttl=None if durable else 86_400)
            scope, start, end, offset, total, previous, ids = json.loads(raw)
            if scope != binding:
                raise ValueError("wrong_scope")
            return _Position(
                date.fromisoformat(start), date.fromisoformat(end), offset, total, tuple(previous), tuple(ids)
            )
        except (InvalidToken, ValueError, TypeError):
            raise ValueError("invalid_continuation") from None

    async def page(
        self,
        owner: str,
        query: MonitoringQuery,
        continuation: str | None = None,
        *,
        confirmed_ids: tuple[str, ...] = (),
        durable: bool = False,
    ) -> MonitoringPage:
        """Read one fixed window slice. Retry failures with the unchanged input token.

        Reserve durable mode for checkpoints read from trusted worker storage.
        Caller-supplied preview tokens expire after one day.
        """
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("owner_required")
        if not isinstance(durable, bool):
            raise ValueError("invalid_durable_mode")
        expected = ("A" if query.orcid else "") + ("S" if query.issn else "")
        if not isinstance(confirmed_ids, tuple) or (confirmed_ids and _identity_kinds(confirmed_ids) != expected):
            raise ValueError("invalid_confirmed_ids")
        pinned = tuple(sorted(confirmed_ids))
        # Authenticate purpose with the owner and query so an expired preview can
        # never be resumed under the worker's unlimited lifetime.
        purpose = "radar-worker-v1" if durable else "radar-v2"
        # Preserve the serialized binding of topic continuations issued before citation watches.
        serialized = query.model_dump_json(exclude={"cites"} if query.cites is None else set())
        scope = [purpose, owner, serialized, pinned]
        binding = hashlib.sha256(json.dumps(scope).encode()).hexdigest()
        pos = (
            self._resume(continuation, binding, durable=durable)
            if continuation is not None
            else _Position(query.start, query.end, confirmed=pinned)
        )
        window = query.model_copy(update={"start": pos.start, "end": pos.end})
        page = await self._router.monitor_page(window, pos.offset)
        if isinstance(page, MonitoringPage):
            return MonitoringPage(page.status, continuation, retry_after=page.retry_after)
        if type(page.total) is not int or page.total < 0:
            return MonitoringPage("invalid_response", continuation)
        count = len(page.records) + page.skipped
        midpoint = pos.start + timedelta(days=(pos.end - pos.start).days // 2)
        half = _Position(pos.start, midpoint, confirmed=pos.confirmed)
        restart = self._seal(binding, half)
        if pos.total is not None and page.total != pos.total:
            return MonitoringPage("incomplete", continuation, restart=restart)
        if count != min(query.page_size, page.total - pos.offset):
            return MonitoringPage("incomplete", continuation, restart=restart)
        if count:
            try:
                kinds = _identity_kinds(tuple(page.identities))
            except ValueError:
                return MonitoringPage("invalid_response", continuation)
            if any(not isinstance(label, str) or not label.strip() for label in page.identities.values()):
                return MonitoringPage("invalid_response", continuation)
            if len(kinds) < len(expected):
                return MonitoringPage("unresolved_identity", continuation)
            if kinds != expected or (pos.confirmed and tuple(sorted(page.identities)) != pos.confirmed):
                return MonitoringPage("ambiguous_identity", continuation)
        # Basic paging is bounded at 10k. Split dense intervals before emitting any hits.
        if page.total > (10_000 // query.page_size * query.page_size):
            if pos.start == pos.end:
                return MonitoringPage("overflow", continuation)
            return MonitoringPage("more", restart, restart=restart)

        ids = pos.confirmed or tuple(sorted(page.identities))
        # Check provider IDs before DOI merging. Distinct provider works may share a DOI.
        # Bound the token to one page of compact fingerprints, even for long IDs.
        try:
            fingerprints = {_record_fingerprint(query.provider, record) for record in page.records}
        except (AttributeError, KeyError, TypeError, ValueError):
            return MonitoringPage("invalid_response", continuation)
        if len(fingerprints) != len(page.records) or not fingerprints.isdisjoint(pos.previous):
            return MonitoringPage("stalled", continuation, restart=restart)
        try:
            version = self._router.catalog_version
            records = [record for record in page.records if _normalizes(record, version)]
            if not records and len(page.records) > 1:
                return MonitoringPage("invalid_response", continuation)
            skipped = count - len(records)
            results = tuple(normalize_and_merge_records(records, catalog_version=version))
            # Reuse singletons. Only merged groups require fresh per-record normalization.
            key = f"{query.provider}_id"
            singletons = {r.provider_ids[key]: r for r in results if len(r.merged_provenance) == 1}
            observations = tuple(
                singletons.get(record["provider_ids"][key]) or normalize_and_merge_records([record], version)[0]
                for record in records
            )
        except (KeyError, TypeError, ValueError):
            return MonitoringPage("invalid_response", continuation)
        if pos.offset + count < page.total:
            next_pos = _Position(pos.start, pos.end, pos.offset + count, page.total, tuple(sorted(fingerprints)), ids)
        elif pos.end < query.end:
            next_pos = _Position(pos.end + timedelta(days=1), query.end, confirmed=ids)
        elif expected and not ids:
            return MonitoringPage("unresolved_identity", continuation)
        else:
            next_pos = None
        return MonitoringPage(
            "more" if next_pos else "complete",
            self._seal(binding, next_pos) if next_pos else None,
            results,
            page.identities,
            observations=observations,
            record_count=len(observations),
            skipped=skipped,
            restart=restart,
        )

    def _seal(self, binding: str, pos: _Position) -> str:
        """Seal a numeric position without preserving provider URLs or secrets."""
        data = [binding, pos.start.isoformat(), pos.end.isoformat(), pos.offset, pos.total, pos.previous, pos.confirmed]
        token: str = self._tokens.encrypt(json.dumps(data).encode()).decode("ascii")
        return token
