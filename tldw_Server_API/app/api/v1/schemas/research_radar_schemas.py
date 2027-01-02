"""Bounded, owner-independent inputs and public Research Radar views."""

from typing import Annotated, Any, Literal, Self
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tldw_Server_API.app.api.v1.schemas.pagination import CursorPaginationMeta, OffsetPaginationMeta


class RadarInput(BaseModel):
    """Reject client-supplied owner IDs and accidental type coercion."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class RadarQuery(RadarInput):
    """Shared search criteria. Discovery validates each selected provider's filters."""

    text: str = Field(min_length=1, max_length=256)
    providers: list[Literal["openalex", "arxiv"]] = Field(min_length=1, max_length=2)
    orcid: str | None = Field(default=None, max_length=64)
    issn: str | None = Field(default=None, max_length=10)
    category: str | None = Field(default=None, max_length=28)

    @field_validator("providers")
    @classmethod
    def unique_providers(cls, value: list[str]) -> list[str]:
        """Avoid charging the same source twice."""
        if len(set(value)) != len(value):
            raise ValueError("duplicate_provider")
        return value


class RadarSchedule(RadarInput):
    """One daily wall-clock occurrence in a specific IANA zone."""

    local_time: str = Field(pattern=r"^(?:[01][0-9]|2[0-3]):[0-5][0-9]$")
    timezone: str = Field(min_length=1, max_length=128)

    @field_validator("timezone")
    @classmethod
    def valid_zone(cls, value: str) -> str:
        """Reject unknown time zones before schedule registration."""
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError, UnicodeError):
            raise ValueError("invalid_timezone") from None
        return value


class RadarLimits(RadarInput):
    """Hard bounds for initial history and subsequent processing."""

    initial_days: int = Field(default=7, ge=1, le=31)
    works_per_run: int = Field(default=200, ge=1, le=500)
    cards_per_day: int = Field(default=20, ge=0, le=100)


ConfirmedIDs = Annotated[list[Annotated[str, Field(pattern=r"^[AS][0-9]{1,24}$")]], Field(max_length=2)]
IdentityToken = Annotated[str, Field(min_length=1, max_length=4096)]
PositiveID = Annotated[int, Field(ge=1, le=2**63 - 1)]


class AnalysisTarget(RadarInput):
    """The operator-configured model explicitly confirmed by the reader."""

    provider: str = Field(min_length=1, max_length=48)
    model: str = Field(min_length=1, max_length=128)


class RadarSettings(BaseModel):
    """Empty labels indicate that card analysis is unavailable."""

    provider: str
    model: str
    cards_per_day: int
    ranking_enabled: bool = False
    trends_enabled: bool = False
    citations_enabled: bool = False
    exploration_enabled: bool = False
    inspection_enabled: bool = True
    external_passages_enabled: bool = False


class RadarDelivery(RadarInput):
    """Enable only known channels. Resolve recipients through the account."""

    max_items: int = Field(default=10, ge=1, le=20)
    email: bool = False
    audio: bool = False
    chatbook: bool = False


class RadarPreview(RadarInput):
    """Sample provider results without registering a monitor."""

    query: RadarQuery
    schedule: RadarSchedule | None = None
    limits: RadarLimits = Field(default_factory=RadarLimits)
    confirmed_ids: ConfirmedIDs = Field(default_factory=list)


class MonitorCreate(RadarPreview):
    """Idempotent confirmation of a Watchlist-bound search."""

    watchlist_id: PositiveID
    schedule: RadarSchedule
    identity_token: IdentityToken | None = None
    confirmation_key: str = Field(min_length=1, max_length=128)
    analysis_enabled: bool = False
    analysis_target: AnalysisTarget | None = None
    delivery: RadarDelivery | None = None


class MonitorPatch(RadarInput):
    """Apply one optimistic edit, including pause, resume or restore."""

    revision: PositiveID
    query: RadarQuery | None = None
    confirmed_ids: ConfirmedIDs | None = None
    identity_token: IdentityToken | None = None
    schedule: RadarSchedule | None = None
    limits: RadarLimits | None = None
    analysis_enabled: bool | None = None
    analysis_target: AnalysisTarget | None = None
    delivery: RadarDelivery | None = None
    paused: bool | None = None
    restore: bool | None = None

    @model_validator(mode="after")
    def require_changes(self) -> Self:
        """Omitted fields are unchanged and null is never a replacement."""
        fields = self.model_fields_set - {"revision", "identity_token"}
        if not fields or any(getattr(self, field) is None for field in fields):
            raise ValueError("missing_change")
        return self


class MonitorPurge(RadarInput):
    """A destructive operation requires a separate explicit confirmation."""

    revision: PositiveID
    confirm: bool

    @field_validator("confirm")
    @classmethod
    def require_confirmation(cls, value: bool) -> bool:
        """Reject negative or missing consent."""
        if not value:
            raise ValueError("confirmation_required")
        return value


class ProviderSample(BaseModel):
    """Provider coverage, resolved identities and a bounded sample."""

    status: str
    identities: dict[str, str]
    identity_token: IdentityToken | None = Field(default=None, exclude_if=lambda value: value is None)
    truncated: bool
    results: list[dict[str, Any]]


class RadarPreviewResult(BaseModel):
    """A sample and its coverage by provider."""

    query: dict[str, Any]
    providers: dict[str, ProviderSample]
    next_run_at: str | None = Field(default=None, exclude_if=lambda value: value is None)


class Monitor(BaseModel):
    """Current owner-visible monitor state without internal checkpoints."""

    id: str
    watchlist_id: int
    watchlist_name: str | None = Field(default=None, exclude_if=lambda value: value is None)
    job_id: int
    revision: int
    status: str
    generation: str | None = None
    spec: dict[str, Any]
    health: dict[str, Any] = Field(default_factory=dict)
    next_run_at: str | None = None


class MonitorList(BaseModel):
    """Page of the owner's monitors."""

    items: list[Monitor]
    settings: RadarSettings
    pagination: OffsetPaginationMeta


class AcademicMatch(BaseModel):
    """A work's membership in a Watchlist."""

    id: str
    watchlist_id: int
    work_id: str
    title: str
    feedback_allowed: bool = True
    feedback: Literal["relevant", "irrelevant"] | None = None
    triage: str
    first_seen: str
    eligible: bool
    review: bool


class PaperClaim(BaseModel):
    """An exact passage in one retained abstract."""

    field: Literal["research_question", "method", "principal_finding", "limitations"]
    text: str
    excerpt: str
    start: int
    end: int
    evidence_version: str
    locator: str


class PaperCard(BaseModel):
    """A paper remains readable in every analysis state."""

    status: Literal["metadata", "pending", "deferred", "failed", "ready"]
    observation_id: str
    reason: str | None = None
    next_eligible_at: str | None = None
    version: str | None = None
    provider: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    analyzed_at: str | None = None
    claims: list[PaperClaim] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)


class PaperSummary(BaseModel):
    """Owner-visible count of distinct matches by analysis state."""

    pending: int = 0
    deferred: int = 0
    ready: int = 0
    failed: int = 0
    oldest_pending_at: str | None = None


class FrozenPaper(BaseModel):
    """Evidence captured at the scheduled cutoff."""

    id: str
    work_id: str
    first_seen: str
    title: str
    monitor_id: str
    reason: str
    observation: dict[str, Any]
    card: PaperCard


class RadarBriefing(BaseModel):
    """The public selection excludes delivery configuration and internal leases."""

    id: str
    monitor_id: str
    watchlist_id: int
    job_id: int
    run_id: int
    revision: int
    occurrence: dict[str, str]
    providers: dict[str, dict[str, Any]]
    selected: list[FrozenPaper]
    omitted_count: int
    status: str
    artifact_status: str | None = None
    delivery_status: str | None = None
    output_id: int | None = None


class AcademicMatchDetail(AcademicMatch):
    """Authorized evidence for the requested match."""

    observations: list[dict[str, Any]]
    card: PaperCard | None = None
    monitor_id: str | None = None
    reason: str | None = None


class AcademicMatches(BaseModel):
    """Matches ordered by the store and scoped to one selection."""

    items: list[AcademicMatch]
    pagination: CursorPaginationMeta


RadarDigest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class RadarSelection(RadarInput):
    """Bind one member to the exact observation seen by the user."""

    match_id: RadarDigest
    observation_id: RadarDigest


class RadarHandoff(RadarInput):
    """Only explicit confirmation allows provider access for missing Media."""

    workspace_id: str = Field(min_length=1, max_length=128, pattern=r"^[^\x00-\x1f]+$")
    confirm_full_text: bool
    selections: list[RadarSelection] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def unique_matches(self) -> Self:
        """Avoid ambiguous retries of two versions of one member."""
        if len({item.match_id for item in self.selections}) != len(self.selections):
            raise ValueError("duplicate_selection")
        return self


class RadarHandoffOutcome(RadarSelection):
    """A ready, pending or unresolved selection in request order."""

    status: Literal["existing", "added", "processing", "metadata_only", "restricted", "failed"]
    media_id: int | None = None
    source_id: str | None = None
    reason: str | None = None
    observation_href: str | None = None


class RadarHandoffResult(BaseModel):
    """Results for one confirmed batch."""

    outcomes: list[RadarHandoffOutcome]


class RadarObservation(BaseModel):
    """Exact historical evidence retained by the owner."""

    work_id: RadarDigest
    id: RadarDigest
    discovered_at: str
    record: dict[str, Any]


ExplorationMode = Literal["similar", "citers", "references"]


class RadarExplorationRequest(RadarInput):
    """Supply a ranking intent without choosing a provider, seed or URL."""

    mode: ExplorationMode
    intent: str = Field(min_length=1, max_length=256, pattern=r"^[^\x00-\x1f\x7f]+$")
    limit: int = Field(default=10, ge=1, le=20)


class RadarRelatedPaper(BaseModel):
    """An ephemeral publication lead with a resolver link."""

    paper_id: str
    title: str
    primary_id: str
    url: str
    score: float | None


class RadarExplorationResult(RadarSelection):
    """Keep the observation, direction and provider visible on every result."""

    provider: Literal["firecrawl"] = "firecrawl"
    seed_id: str | None
    mode: ExplorationMode
    status: Literal["ok", "unsupported_seed", "not_indexed"]
    items: list[RadarRelatedPaper]
    pool_size: int
    unlinked_count: int
    truncated: bool


class RadarPassageRequest(RadarInput):
    """Only a deliberate source choice can send a question to the external reader."""

    source: Literal["local", "firecrawl"]
    question: str = Field(min_length=1, max_length=256, pattern=r"^[^\x00-\x1f\x7f]+$")


class RadarPassageLocator(RadarInput):
    """Unicode code point offsets into a particular current Media version."""

    media_id: int = Field(ge=1, le=2**63 - 1)
    version_number: int = Field(ge=1, le=2**63 - 1)
    start: int = Field(ge=0, lt=500_000)
    end: int = Field(ge=1, le=500_000)
    digest: RadarDigest

    @model_validator(mode="after")
    def validate_span(self) -> Self:
        """Exclude empty, reversed and excessive quote windows."""
        if not 0 < self.end - self.start <= 480:
            raise ValueError("invalid_span")
        return self


class RadarPassage(BaseModel):
    """Only a matching local text slice has a resolvable locator."""

    rank: int
    excerpt: str = Field(min_length=1, max_length=480)
    verified: bool
    locator: RadarPassageLocator | None = None


class RadarPassageResult(RadarSelection):
    """Per-question quote yield and provenance, separate from any claim verdict."""

    source: Literal["local", "firecrawl"]
    status: Literal["ok", "no_match", "unavailable"]
    retrieved_at: str
    verified_count: int = 0
    seed_id: str | None = None
    paper_id: str | None = None
    truncated: bool = False
    items: list[RadarPassage] = Field(max_length=4)


class CitationPreviewRequest(RadarInput):
    """Allow only timing and budget choices for the retained seed."""

    schedule: RadarSchedule
    initial_days: int = Field(default=7, ge=1, le=31)
    works_per_run: int = Field(default=20, ge=1, le=50)


class CitationConfirmRequest(CitationPreviewRequest):
    """Require a separate affirmative action and the exact preview."""

    preview_token: IdentityToken
    confirm: bool

    @field_validator("confirm")
    @classmethod
    def affirmative(cls, value: bool) -> bool:
        """Reject a declined or non-boolean confirmation."""
        if not value:
            raise ValueError("confirmation_required")
        return value


class CitationSample(BaseModel):
    """Show only identifying bibliographic fields in the preview."""

    title: str
    record_id: str
    published_at: str | None


class CitationPreviewResult(RadarSelection):
    """Report the one-hop contract even when sampling was incomplete."""

    watchlist_id: PositiveID
    provider: Literal["openalex"]
    seed_id: str
    direction: Literal["citers"]
    depth: Literal[1]
    requests_per_run: Literal[1]
    works_per_run: int
    initial_days: int
    schedule: RadarSchedule
    next_run_at: str
    status: str
    truncated: bool
    results: list[CitationSample]
    preview_token: IdentityToken | None


class RadarFeedback(RadarInput):
    """One explicit vote, or null to remove this member's vote."""

    watchlist_id: PositiveID
    match_id: RadarDigest
    rating: Literal["relevant", "irrelevant"] | None


class RadarRankingConsent(RadarInput):
    """Require an explicit action to rank or erase judgments."""

    watchlist_id: PositiveID
    confirm: bool

    @field_validator("confirm")
    @classmethod
    def affirmative(cls, value: bool) -> bool:
        """Do nothing on a declined action."""
        if not value:
            raise ValueError("confirmation_required")
        return value


class RadarFeedbackCleared(BaseModel):
    """Return only the scope and number of erased judgments."""

    watchlist_id: int
    cleared: int


class RadarRankingRequest(RadarRankingConsent):
    """Optional Workspace context applies to one computation."""

    workspace_id: str | None = Field(default=None, min_length=1, max_length=128, pattern=r"^[^\x00-\x1f]+$")


class RankedPaper(BaseModel):
    """One unjudged member with normalized components."""

    id: RadarDigest
    title: str
    first_seen: str
    feedback: None = None
    score: float = Field(ge=0, le=1)
    feedback_score: float = Field(ge=0, le=1)
    workspace_score: float | None = Field(ge=0, le=1)
    novelty_score: float = Field(ge=0, le=1)


class RadarRankingResult(BaseModel):
    """Expose sample sizes and both precision measurements without returning training data."""

    watchlist_id: int
    workspace_id: str | None
    status: Literal["ranked", "insufficient", "regressed", "unavailable", "no_candidates"]
    training_count: int
    held_out_count: int
    candidate_count: int
    workspace_count: int
    precision_at_10: float | None = None
    chronological_precision_at_10: float | None = None
    items: list[RankedPaper] = Field(max_length=10)


class TrendPeriod(BaseModel):
    """Inclusive UTC publication bounds and the distinct Watchlist denominator."""

    start: str
    end: str
    count: int
    corpus: int
    share: float | None


class TrendPaper(BaseModel):
    """Reference to a contributing publication and its exact retained evidence."""

    match_id: str
    observation_id: str
    title: str
    published_at: str


class RadarTrends(BaseModel):
    """Live comparison with the reasons a change estimate may be withheld."""

    monitor_id: str
    days: int
    minimum_sample: int
    previous: TrendPeriod
    current: TrendPeriod
    relative_change: float | None
    warnings: list[Literal["coverage", "unresolved", "zero_baseline", "small_sample"]]
    incomplete_providers: list[str]
    excluded: int
    papers: list[TrendPaper]
    next_offset: int | None
