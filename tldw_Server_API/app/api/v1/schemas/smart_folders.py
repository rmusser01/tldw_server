"""Validated Smart Folder expressions and article-free explanations."""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import datetime, timezone
from functools import cached_property
from typing import Annotated, Any, Literal
from unicodedata import normalize
from uuid import UUID, uuid4

import regex
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    StrictBool,
    field_validator,
    model_validator,
)

MAX_DEPTH = 8
MAX_PREDICATES = 64
UNAVAILABLE_FIELDS = frozenset({"author", "language", "categories"})
RuleField = Literal[
    "title", "summary", "content", "url", "tags", "source_uid", "published_at", "author", "language", "categories"
]
RuleOperator = Literal[
    "contains", "equals", "phrase", "prefix", "suffix", "regex", "before", "after", "on_or_before", "on_or_after"
]
DATE_OPERATORS = frozenset({"before", "after", "on_or_before", "on_or_after"})
Cosine = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False, strict=True)]
ExceptionKind = Literal["include_entry", "exclude_entry", "exclude_source"]


class Semantic(BaseModel):
    """One topic, compared inclusively against an explicit cosine threshold."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)
    type: Literal["semantic"]
    topic: str = Field(min_length=1, max_length=1000)
    threshold: Cosine


class Predicate(BaseModel):
    """One condition. Selector values are strings on the wire, including UUIDs and instants."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    type: Literal["predicate"]
    field: RuleField
    operator: RuleOperator
    value: str = Field(min_length=1, max_length=1000)

    @cached_property
    def pattern(self) -> regex.Pattern:
        """Reuse this predicate's compiled pattern. The engine still manages locale metadata."""
        expression = self.value
        if self.operator == "phrase":
            expression = r"(?<!\w)" + regex.escape(normalize("NFC", expression)) + r"(?!\w)"
        return regex.compile(expression, regex.IGNORECASE | regex.FULLCASE, cache_pattern=False)

    @cached_property
    def instant(self) -> datetime:
        """Require an explicit time zone on a publication boundary."""
        instant = datetime.fromisoformat(self.value[:-1] + "+00:00" if self.value.endswith("Z") else self.value)
        if instant.tzinfo is None:
            raise ValueError("Publication boundaries require a time zone")
        return instant

    @model_validator(mode="after")
    def validate_condition(self) -> Predicate:
        """Reject incompatible operators and invalid selectors during request validation."""
        if not self.value.strip():
            raise ValueError("Enter a nonblank rule value")
        if self.field == "published_at":
            if self.operator not in DATE_OPERATORS:
                raise ValueError("Publication time requires a date comparison")
            _ = self.instant
        elif self.field == "source_uid":
            if self.operator != "equals":
                raise ValueError("Select a source by its exact UUID")
            UUID(self.value)
        elif self.field in {"tags", "categories"}:
            if self.operator != "contains":
                raise ValueError("Select an exact tag or category")
        elif self.operator in DATE_OPERATORS:
            raise ValueError("Date comparisons require publication time")
        elif self.operator in {"regex", "phrase"}:
            # Exclude debug and verbose modes before compilation. Verbose mode can
            # split repeat counts across whitespace, bypassing the three-digit bound.
            if self.operator == "regex" and re.search(r"\(\?[a-zA-Z0-9-]*[dx]|\{\d{4,}|\{\d*,\d{4,}", self.value):
                raise ValueError("Unsupported regex flag or repeat count")
            try:
                _ = self.pattern
            except (regex.error, ValueError, OverflowError, RecursionError):
                raise ValueError("Invalid regular expression") from None
        return self


class RuleGroup(BaseModel):
    """An ordered conjunction, disjunction or single negation."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    type: Literal["group"]
    operator: Literal["and", "or", "not"]
    children: tuple[RuleNode, ...] = Field(min_length=1, max_length=MAX_PREDICATES)

    @model_validator(mode="after")
    def validate_arity(self) -> RuleGroup:
        """Negating a group requires an explicit inner AND or OR."""
        if self.operator == "not" and len(self.children) != 1:
            raise ValueError("NOT takes exactly one condition")
        return self


RuleNode = Annotated[RuleGroup | Predicate | Semantic, Field(discriminator="type")]
RuleGroup.model_rebuild()


class Rule(RootModel[RuleNode]):
    """A complete expression with a single budget across all of its branches."""

    model_config = ConfigDict(frozen=True)

    @model_validator(mode="before")
    @classmethod
    def bound_tree(cls, value: Any) -> Any:
        """Check raw JSON before Pydantic recurses or compiles any expressions."""
        pending = [(value, 1)]
        count = 0
        while pending:
            node, depth = pending.pop()
            if depth > MAX_DEPTH:
                raise ValueError("Rules may be at most eight levels deep")
            children: object
            if isinstance(node, RuleGroup):
                children = node.children
            elif isinstance(node, dict) and node.get("type") == "group":
                children = node.get("children")
            else:
                count += 1
                continue
            if not isinstance(children, (list, tuple)) or not children:
                raise ValueError("A group needs at least one child")
            if count + len(children) + len(pending) > MAX_PREDICATES:
                raise ValueError("A rule may have at most 64 conditions")
            pending.extend((child, depth + 1) for child in children)
        return value

    def predicates(self) -> Iterator[Predicate | Semantic]:
        """Visit every leaf for capability and source ownership checks."""
        pending = [self.root]
        while pending:
            node = pending.pop()
            if isinstance(node, RuleGroup):
                pending.extend(reversed(node.children))
            else:
                yield node

    def unavailable_fields(self) -> set[str]:
        """Identify selectors that the current collector cannot retain."""
        return {
            node.field for node in self.predicates() if isinstance(node, Predicate) and node.field in UNAVAILABLE_FIELDS
        }

    @cached_property
    def topics(self) -> tuple[Semantic, ...]:
        """Assign private topic indexes in authored order, even across skipped branches."""
        return tuple(node for node in self.predicates() if isinstance(node, Semantic))

    def source_uids(self) -> frozenset[UUID]:
        """Return source filters that need independent owner validation."""
        return frozenset(
            UUID(p.value) for p in self.predicates() if isinstance(p, Predicate) and p.field == "source_uid"
        )


class RuleReason(BaseModel):
    """Identify the evaluated condition by child indexes without duplicating its text."""

    path: tuple[int, ...]
    field: RuleField | Literal["semantic", "exception"]
    operator: RuleOperator | Literal["similarity"] | ExceptionKind
    truth: bool | None
    issue: Literal["missing", "unavailable", "timeout"] | None = None
    score: Cosine | None = None
    threshold: Cosine | None = None


class Decision(BaseModel):
    """Only true admits an article. Unknown leaves may require additional inputs."""

    truth: bool | None
    reasons: list[RuleReason]
    pending: list[str] = Field(default_factory=list)


class Scope(BaseModel):
    """Select the union of live identities. Only an explicit all includes every source."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    mode: Literal["selected", "all"] = "selected"
    watchlist_uids: frozenset[UUID] = frozenset()
    group_uids: frozenset[UUID] = frozenset()
    source_uids: frozenset[UUID] = frozenset()

    @model_validator(mode="after")
    def validate_selection(self) -> Scope:
        """Do not silently discard narrower selectors."""
        if self.mode == "all" and (self.watchlist_uids or self.group_uids or self.source_uids):
            raise ValueError("All sources cannot be combined with selected sources")
        return self


class History(BaseModel):
    """A closed-open UTC window over the retained slice through the original save."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    mode: Literal["all", "range", "future"] = "all"
    start: AwareDatetime | None = None
    end: AwareDatetime | None = None

    @field_validator("start", "end")
    @classmethod
    def to_utc(cls, value: datetime | None) -> datetime | None:
        """Treat each local endpoint independently, including across clock changes."""
        try:
            return value.astimezone(timezone.utc) if value else None
        except OverflowError:
            raise ValueError("History boundary is outside the UTC calendar") from None

    @model_validator(mode="after")
    def validate_window(self) -> History:
        """Require two ordered instants only for a range."""
        if self.mode == "range":
            if self.start is None or self.end is None or self.start >= self.end:
                raise ValueError("Select a start before the exclusive end")
        elif self.start is not None or self.end is not None:
            raise ValueError("Only range history can have date boundaries")
        return self

    def includes(self, arrival_seq: int, created_at: datetime, cutoff_seq: int) -> bool:
        """Check time eligibility for membership only, never permission to file."""
        if arrival_seq > cutoff_seq or self.mode == "all":
            return True
        return self.start is not None and self.end is not None and self.start <= created_at < self.end


class FolderDraft(BaseModel):
    """Client-authored definition. An existing UID identifies an edit."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)
    uid: UUID | None = None
    name: str = Field(min_length=1, max_length=200)
    scope: Scope
    rule: Rule
    history: History = History()
    file_on_match: bool = False
    independent: bool = False
    grouping: Literal["exact", "separate", "similar"] = "exact"
    similarity_threshold: Cosine | None = None

    @model_validator(mode="after")
    def check_similarity(self) -> FolderDraft:
        """Grouping has its own cutoff, independent of every relevance threshold."""
        if (self.grouping == "similar") != (self.similarity_threshold is not None):
            raise ValueError("Only similar grouping requires a similarity threshold")
        return self

    @property
    def needs_vectors(self) -> bool:
        """Route even local inference through the dedicated Jobs type."""
        return self.grouping == "similar" or bool(self.rule.topics)

    @field_validator("grouping", mode="before")
    @classmethod
    def canonical_grouping(cls, value: object) -> object:
        """Old stored definitions called separate entries 'none'."""
        return "separate" if value == "none" else value

    @field_validator("rule")
    @classmethod
    def require_supported_fields(cls, rule: Rule) -> Rule:
        """Prevent saving an expression the current collector cannot evaluate."""
        if missing := rule.unavailable_fields():
            raise ValueError("Unavailable collector fields: " + ", ".join(sorted(missing)))
        return rule


class Folder(FolderDraft):
    """A saved definition with separate write, evaluation and publication versions."""

    uid: UUID
    owner: str
    revision: int
    rule_revision: int
    active_revision: int | None
    cutoff_seq: int
    filing_from_seq: int | None
    scope_version: int


EmbeddingField = Literal["title", "summary", "content"]
GrantPurpose = Literal["preview", "ongoing"]


class FolderProvider(BaseModel):
    """Public transport identity, excluding secrets and local model paths."""

    model_config = ConfigDict(frozen=True)
    id: str
    provider: str
    model: str
    endpoint: str | None
    local: bool
    max_characters: int = 8000


class GrantRequest(BaseModel):
    """An affirmative choice for one displayed destination and exact data scope."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    purpose: GrantPurpose
    provider_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    draft: FolderDraft
    expected_revision: int | None = Field(None, gt=0)
    fields: tuple[EmbeddingField, ...] = Field(min_length=1, max_length=3)
    allow_future: StrictBool
    approved: StrictBool

    @model_validator(mode="after")
    def check_consent(self) -> GrantRequest:
        """A preview cannot grant future access or silently become an edit."""
        if not self.approved or (self.purpose == "preview" and self.allow_future):
            raise ValueError("invalid_folder_consent")
        if (self.draft.uid is None) != (self.expected_revision is None):
            raise ValueError("folder_edit_requires_uid_and_revision")
        if len(set(self.fields)) != len(self.fields):
            raise ValueError("duplicate_embedding_fields")
        return self


class Grant(BaseModel):
    """An opaque, owner-private approval for a preview or a saved revision."""

    uid: UUID
    purpose: GrantPurpose
    provider: FolderProvider
    folder_uid: UUID | None
    fields: tuple[EmbeddingField, ...]
    allow_future: bool
    expires_at: AwareDatetime | None


class ScanRequest(BaseModel):
    """A server-issued original scan intent. The client receives only opaque continuations."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    scan_uid: UUID = Field(default_factory=uuid4)
    grant_uid: UUID | None = None
    semantic: bool = False
    mode: Literal["sample", "preview", "incremental", "rebuild"]
    folder_uid: UUID | None = None
    revision: int | None = Field(default=None, gt=0)
    authored_revision: int | None = Field(default=None, gt=0)
    scope_version: int | None = Field(default=None, ge=0)
    cutoff_seq: int | None = Field(default=None, ge=0)
    draft: FolderDraft | None = None
    entry_uids: tuple[UUID, ...] = Field(default=(), max_length=500)

    @model_validator(mode="after")
    def check_address(self) -> ScanRequest:
        """Allow drafts only for temporary scans and narrow only samples and delivery updates."""
        if self.draft is not None:
            if self.mode not in {"sample", "preview"} or self.folder_uid not in (None, self.draft.uid):
                raise ValueError("Invalid draft address")
        elif self.folder_uid is None or self.revision is None or self.scope_version is None:
            raise ValueError("A saved scan requires a folder, rule revision and scope version")
        if self.entry_uids and self.mode not in {"sample", "incremental"}:
            raise ValueError("Full scans cannot omit retained entries")
        return self


class ScanResult(Decision):
    """One explanation and the versions it describes, with no article content."""

    entry_uid: UUID
    source_uid: UUID
    period: int
    arrival_seq: int
    read_version: int
    is_history: bool
    stale: bool = False


class ScanPage(BaseModel):
    """Page-local explanations plus cumulative, explicitly partial scan totals."""

    scan_uid: UUID
    snapshot_uid: UUID
    cutoff_seq: int
    next_cursor: str | None
    state: Literal["scanning", "ready", "pending", "published", "catching_up"]
    reason_code: Literal["folder_provider_unavailable", "evaluation_pending"] | None = None
    results: list[ScanResult]
    processed: int
    total: int
    matched: int
    group_count: int
    unread_groups: int
    cluster_count: int = 0
    unread_clusters: int = 0
    grouping_incomplete: bool = False
    manual_exact_groups: int = 0
    pending: int
    added: int
    removed: int
    unchanged: int
    complete: bool
    estimated: bool
    warning: bool
    protected_sources: int
    protected_articles: int
    unread_sources: int
    unread_articles: int
    unresolved_articles: int
    expires_at: AwareDatetime


PauseMode = Literal["none", "filing", "processing"]


class ExceptionChange(BaseModel):
    """Only an explicit null removes an override."""

    model_config = ConfigDict(extra="forbid")
    kind: ExceptionKind | None


class FolderException(BaseModel):
    """Resolve labels from eligible originals only. Dormant overrides remain removable."""

    target_uid: UUID
    kind: ExceptionKind
    source_uid: UUID
    source_name: str | None
    title: str | None
    dormant_reason: Literal["source_excluded", "unavailable", "outside_history"] | None = None


class ExceptionPage(BaseModel):
    """An owner's bounded list at the observed authored revision."""

    revision: int
    scope_version: int
    items: list[FolderException]
    next_offset: int | None
    next_cursor: str | None


class FolderPause(BaseModel):
    """Change pause state separately from replacing a definition."""

    model_config = ConfigDict(extra="forbid")
    pause: PauseMode


class FilingConfirmation(BaseModel):
    """The approved snapshot is opaque and never accepts additional target IDs."""

    model_config = ConfigDict(extra="forbid")
    preview_uid: UUID
    include_protected: bool = Field(False, strict=True)


class FilingAttribution(BaseModel):
    """A live automatic contribution to the current source read decision."""

    folder_uid: UUID
    folder_name: str
    batch_uid: UUID


class FilingTarget(BaseModel):
    """Resolve labels from live records, retaining only the identity after removal."""

    uid: UUID
    kind: Literal["source", "article", "unavailable"]
    title: str | None = None
    source_name: str | None = None


class FilingBatch(BaseModel):
    """An owner-scoped automatic action, with independently reversible targets."""

    uid: UUID
    folder_uid: UUID
    revision: int
    created_at: AwareDatetime
    source_count: int
    article_count: int
    target_count: int
    skipped_count: int
    pending_count: int
    affected: tuple[FilingTarget, ...] = ()
    entry_uids: tuple[UUID, ...] = ()
    article_uids: tuple[UUID, ...] = ()
    eligible: tuple[UUID, ...] = ()
    skipped: dict[UUID, str] = Field(default_factory=dict)
    pending: tuple[UUID, ...] = ()
    undone: bool = False
    next_offset: int | None = None


class FolderCapabilities(BaseModel):
    """Server-enforced rollout and collector support for this owner."""

    enabled: bool
    reader_ready: bool
    filing: bool = False
    independent: bool = False
    semantic: bool = False
    unavailable_fields: tuple[str, ...] = tuple(sorted(UNAVAILABLE_FIELDS))


class Selector(BaseModel):
    """Bridge an existing numeric UI selection to its stable identity."""

    id: int
    uid: UUID
    name: str


class FolderSelectors(BaseModel):
    """Owned live selectors, independent of any current Watchlist."""

    watchlists: list[Selector]
    groups: list[Selector]
    sources: list[Selector]


class FolderHealth(BaseModel):
    """Publication completeness is independent of the current unread count."""

    state: str
    complete: bool
    processed: int
    total: int
    last_success_at: AwareDatetime | None
    reason_code: str | None
    retryable: bool


class FolderSummary(Folder):
    """Definition with a badge and current membership work."""

    unread: int
    unread_articles: int = Field(default=0, description="Unread exact groups across all visible clusters.")
    grouping_incomplete: bool = False
    manual_exact_groups: int = 0
    health: FolderHealth
    operation_uid: UUID | None
    grant_uid: UUID | None = None
    grant: Grant | None = None
    pause: PauseMode = "none"
    pending_historical_confirmation: bool = False


class FolderList(BaseModel):
    """The signed-in reader's topic folders."""

    folders: list[FolderSummary]


class ArticleSummary(BaseModel):
    """One retained occurrence, with live decisions and per-copy evidence."""

    uid: UUID
    source_uid: UUID
    source_name: str
    title: str | None
    url: str | None
    summary: str | None
    published_at: str | None
    arrival_seq: int
    is_read: bool
    source_read: bool = False
    automatic_filings: list[FilingAttribution] = Field(default_factory=list)
    shared_read: bool
    local_read: bool | None = None
    reviewed: bool
    read_version: int
    review_version: int
    period: int
    reasons: list[RuleReason]
    stale: bool = False


class ArticleGroup(BaseModel):
    """One visible article and the bounded first page of its represented copies."""

    uid: UUID
    entry_uids: list[UUID]
    unread: bool
    version: str
    representative: ArticleSummary
    copies: list[ArticleSummary]
    reasons: list[RuleReason]
    copy_count: int
    next_cursor: str | None = None


class Cluster(BaseModel):
    """Expandable presentation only. Only individual exact groups have a read version."""

    uid: UUID
    representative: ArticleGroup
    groups: list[ArticleGroup]
    unread_articles: int


class FolderPage(BaseModel):
    """Current badge and authorized groups, including an opaque observed-page reference."""

    groups: list[ArticleGroup]
    clusters: list[Cluster] = Field(default_factory=list)
    unread_articles: int = Field(default=0, description="Unread exact groups across all pages.")
    grouping_incomplete: bool = False
    manual_exact_groups: int = 0
    next_cursor: str | None
    page_token: UUID
    unread: int
    revision: int
    scope_version: int
    health: FolderHealth


class FolderPreview(BaseModel):
    """A bounded sample never substitutes for the requested full diff."""

    sample: ScanPage
    articles: list[ArticleSummary]
    operation_uid: UUID | None
    complete: Literal[False] = False


class FolderOperation(BaseModel):
    """Public progress without the Jobs payload, private request or lease."""

    operation_uid: UUID
    folder_uid: UUID | None
    mode: str
    state: str
    processed: int
    total: int
    reason_code: str | None
    updated_at: AwareDatetime
    preview: ScanPage | None = None
