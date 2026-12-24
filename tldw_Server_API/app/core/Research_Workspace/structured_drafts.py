"""Typed private comparisons and owner corrections (ADR-349). Nothing here reads, stores or calls a model."""

from __future__ import annotations

from dataclasses import asdict, replace
from dataclasses import dataclass as plain
from datetime import datetime
from typing import Annotated, Literal, get_args
from uuid import uuid4

from pydantic import AfterValidator, ConfigDict, Field
from pydantic.dataclasses import dataclass

from ..RAG.rag_service.types import VerificationStatus
from .claim_ledger import Digest, Identifier, InvalidReview, Source, canonical, digest, require_uuid
from .disagreements import (
    DIMENSIONS,
    DIRECTIONS,
    MAX_PAIRS,
    NOT_APPLICABLE,
    Gap,
    Label,
    Position,
    Relation,
    Scope,
    Wording,
    relate,
)

SCHEMA_VERSION = 1  # A new version must still read the question and note of older runs, or reruns lose them.
MAX_QUESTION = 1000
_STRICT = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


def _uuid(value: str) -> str:
    require_uuid(value)
    return value


Uuid = Annotated[str, AfterValidator(_uuid)]
# Rust's regex engine runs this in linear time. PostgreSQL text cannot hold a null byte.
WORDS = r"^[^\x00]*[^\s\x00][^\x00]*$"
# Findings answer the question with single spaces, so the request holds the same text.
Question = Annotated[str, Field(max_length=MAX_QUESTION, pattern=WORDS), AfterValidator(lambda q: " ".join(q.split()))]
Reason = Annotated[str, Field(max_length=1000, pattern=WORDS)]

CoverageState = Literal["usable", "duplicate", "empty", "unavailable", "unsupported", "over_budget"]
AskedState = Literal["ready", "pending", "ended", "closed"]
SearchState = Literal["found", "no_position", "incomplete"]


# What was asked


@dataclass(frozen=True, config=_STRICT)
class Coverage:
    """Why a requested source is or is not part of the comparison."""

    source_id: Identifier
    state: CoverageState


@dataclass(frozen=True, config=_STRICT)
class Manifest:
    """Freshly resolved inputs in the requested order, including excluded sources. No source text."""

    workspace_id: Identifier
    sources: Annotated[tuple[Source, ...], Field(max_length=100)]
    coverage: Annotated[tuple[Coverage, ...], Field(min_length=1, max_length=100)]
    policy_digest: Digest

    def __post_init__(self) -> None:
        asked = [item.source_id for item in self.coverage]
        usable = [item.source_id for item in self.coverage if item.state == "usable"]
        if len(set(asked)) != len(asked) or usable != [source.source_id for source in self.sources]:
            raise InvalidReview("Coverage must account for every requested source once.")

    def content(self) -> Manifest:
        """The same documents without link versions, which also move when a source is only reordered or reviewed."""
        return replace(self, sources=tuple(replace(source, association_version=1) for source in self.sources))

    def same_inputs(self, other: Manifest) -> bool:
        """A later policy marks an old result as outdated. It does not take the result away."""
        return replace(self, policy_digest=other.policy_digest).content() == other.content()

    @property
    def fingerprint(self) -> str:
        """What the owner confirms before a run. It changes with any document or with the policy."""
        return digest(canonical(asdict(self.content())))


@dataclass(frozen=True, config=_STRICT)
class Request:
    """One owner question about one selection. All of it goes into the replay fingerprint."""

    question: Question
    scope: Scope
    manifest: Manifest

    def __post_init__(self) -> None:
        if len(self.manifest.sources) < 2:
            raise InvalidReview("Choose at least two different readable sources.")

    @property
    def source_ids(self) -> tuple[str, ...]:
        return tuple(item.source_id for item in self.manifest.coverage)


# What the machine found


@dataclass(frozen=True, config=_STRICT)
class Search:
    """How completely one source was searched. Only no_position means the source is silent."""

    source_id: Identifier
    state: SearchState
    omitted: Annotated[int, Field(ge=0)] = 0


@dataclass(frozen=True, config=_STRICT)
class Extraction:
    """Attributed positions with the search coverage needed to read their absence."""

    positions: Annotated[tuple[Position, ...], Field(max_length=120)]
    searches: tuple[Search, ...]
    wordings: Annotated[tuple[Wording, ...], Field(max_length=MAX_PAIRS)] = ()


@dataclass(frozen=True, config=_STRICT)
class Group:
    """Positions shown together. Grouping is editorial and never means that every pair conflicts."""

    id: Uuid
    position_ids: Annotated[tuple[str, ...], Field(min_length=1)]
    dismissed: bool = False


@dataclass(frozen=True, config=_STRICT)
class Machine:
    """One immutable run. A reviewer's correction never changes it."""

    request: Request
    extraction: Extraction
    relations: tuple[Relation, ...]
    skipped: int
    groups: tuple[Group, ...]


def _sound(position: Position, asked: Scope) -> bool:
    """Every passage comes from the position's own source. Every scope value has one, or a reason it is unknown."""
    support, gaps = dict(position.scope_passages), dict(position.scope_gaps)
    refs = [*position.passages, *(ref for passages in support.values() for ref in passages)]
    values = {name: getattr(position.scope, name) for name in DIMENSIONS}
    return (
        position.direction in DIRECTIONS
        and position.status in {status.value for status in VerificationStatus}
        and (len(support), len(gaps)) == (len(position.scope_passages), len(position.scope_gaps))
        and set(gaps.values()) <= set(get_args(Gap))
        and set(gaps) == {name for name, value in values.items() if value is None}
        and all(support.values())
        and set(support) == {name for name, value in values.items() if value not in (None, NOT_APPLICABLE)}
        and all(getattr(asked, name) == NOT_APPLICABLE for name, value in values.items() if value == NOT_APPLICABLE)
        and all(ref.source_id == position.source_id and ref.start < ref.end for ref in refs)
    )


def _answered(wordings: tuple[Wording, ...], ids: set[str]) -> bool:
    """Each verdict about wording names one pair of these findings and gives a detail one answer."""
    return len({w.position_ids for w in wordings}) == len(wordings) and all(
        set(w.position_ids) <= ids
        and w.position_ids[0] < w.position_ids[1]
        and {*w.same, *w.different} <= set(DIMENSIONS)
        and not set(w.same) & set(w.different)
        for w in wordings
    )


def first_view(request: Request, extraction: Extraction) -> Machine:
    """Check a finished extraction, compare its pairs and start with one group for the question."""
    sources = [source.source_id for source in request.manifest.sources]
    positions = extraction.positions
    holders = {position.source_id for position in positions}
    for position in positions:
        require_uuid(position.id)
    if (
        [search.source_id for search in extraction.searches] != sources
        or not holders <= set(sources)
        or len({position.id for position in positions}) != len(positions)
        or any(position.proposition != request.question for position in positions)
        or not all(_sound(position, request.scope) for position in positions)
        or not _answered(extraction.wordings, {position.id for position in positions})
        or any(
            search.state != "incomplete" and (search.state == "found") != (search.source_id in holders)
            for search in extraction.searches
        )
    ):
        raise InvalidReview("The comparison result does not match its request.")
    checked = relate(positions, extraction.wordings)
    groups = (Group(str(uuid4()), tuple(p.id for p in positions)),) if positions else ()
    return Machine(request, extraction, checked.relations, checked.skipped, groups)


# What the reviewer changed


@dataclass(frozen=True, config=_STRICT)
class Note:
    """What the owner says would settle the question. A generated suggestion never goes here."""

    text: str
    actor: str


@dataclass(frozen=True, config=_STRICT)
class View:
    """The reviewer's current groups, label corrections and note."""

    groups: tuple[Group, ...]
    labels: tuple[tuple[tuple[str, str], Label], ...] = ()
    note: Note | None = None


@dataclass(frozen=True, kw_only=True, config=_STRICT)
class _Edit:
    operation_id: Uuid


@dataclass(frozen=True, kw_only=True, config=_STRICT)
class _Explained(_Edit):
    reason: Reason


@dataclass(frozen=True, kw_only=True, config=_STRICT)
class Split(_Explained):
    """Replace one group with two or more that together hold the same positions."""

    kind: Literal["split"] = "split"
    group_id: str
    parts: Annotated[tuple[tuple[str, ...], ...], Field(min_length=2)]


@dataclass(frozen=True, kw_only=True, config=_STRICT)
class Merge(_Explained):
    """Replace two or more groups with one."""

    kind: Literal["merge"] = "merge"
    group_ids: Annotated[tuple[str, ...], Field(min_length=2)]


@dataclass(frozen=True, kw_only=True, config=_STRICT)
class Relabel(_Explained):
    """Give one pair a reviewer label. The machine's label, tags and unknowns stay beside it."""

    kind: Literal["relabel"] = "relabel"
    position_ids: tuple[str, str]
    label: Label


@dataclass(frozen=True, kw_only=True, config=_STRICT)
class Dismiss(_Explained):
    """Hide one group."""

    kind: Literal["dismiss"] = "dismiss"
    group_id: str


@dataclass(frozen=True, kw_only=True, config=_STRICT)
class Undo(_Explained):
    """Take back the latest edit still in effect by adding a new version."""

    kind: Literal["undo"] = "undo"
    event_id: str


@dataclass(frozen=True, kw_only=True, config=_STRICT)
class SettlementNote(_Edit):
    """Replace the owner's note about what would settle the question. A blank text removes it."""

    kind: Literal["settlement_note"] = "settlement_note"
    text: Annotated[str, Field(max_length=2000, pattern=r"^[^\x00]*$")]


Edit = Split | Merge | Relabel | Dismiss | Undo | SettlementNote


def correct(machine: Machine, view: View, edit: Edit, actor: str) -> View:
    """Apply one correction to the visible groups. Undo needs history, so the store handles it."""
    open_groups = {group.id: group for group in view.groups if not group.dismissed}

    def regroup(retired: set[str], added: tuple[Group, ...]) -> View:
        return replace(view, groups=tuple(g for g in view.groups if g.id not in retired) + added)

    if isinstance(edit, Undo):
        raise InvalidReview("Undo needs the comparison's history.")
    if isinstance(edit, SettlementNote):
        return replace(view, note=Note(edit.text, actor) if edit.text.strip() else None)
    if isinstance(edit, Relabel):
        first, second = sorted(edit.position_ids)
        pair = (first, second)
        relation = next((r for r in machine.relations if r.position_ids == pair), None)
        labels = dict(view.labels)
        if relation is None or labels.get(pair, relation.label) == edit.label:
            raise InvalidReview("Choose a different label for a compared pair.")
        return replace(view, labels=tuple(sorted({**labels, pair: edit.label}.items())))
    if isinstance(edit, Merge):
        chosen = [open_groups[key] for key in edit.group_ids if key in open_groups]
        if len(chosen) != len(edit.group_ids) or len(set(edit.group_ids)) != len(chosen):
            raise InvalidReview("Choose at least two different visible groups.")
        return regroup(set(edit.group_ids), (Group(str(uuid4()), tuple(p for g in chosen for p in g.position_ids)),))
    group = open_groups.get(edit.group_id)
    if group is None:
        raise InvalidReview("Choose a visible group.")
    if isinstance(edit, Dismiss):
        return replace(view, groups=tuple(replace(g, dismissed=True) if g is group else g for g in view.groups))
    if not all(edit.parts) or sorted(p for part in edit.parts for p in part) != sorted(group.position_ids):
        raise InvalidReview("Place every position of the group in exactly one part.")
    return regroup({group.id}, tuple(Group(str(uuid4()), part) for part in edit.parts))


# Addresses and outcomes


@plain(frozen=True)
class Version:
    """The exact revision a caller saw."""

    workspace_id: str
    comparison_id: str
    revision: int


@plain(frozen=True)
class Draft(Version):
    """One readable version with the machine's result beside the reviewer's view."""

    run_id: str
    machine: Machine
    view: View
    undo_event_id: str | None
    outdated: bool

    @property
    def groups(self) -> tuple[Group, ...]:
        return self.view.groups

    @property
    def note(self) -> Note | None:
        return self.view.note

    def label(self, relation: Relation) -> Label:
        """The reviewer's label when there is one."""
        return dict(self.view.labels).get(relation.position_ids, relation.label)

    def undo_command(self, event_id: str, *, operation_id: str, reason: str) -> Undo:
        return Undo(event_id=event_id, operation_id=operation_id, reason=reason)


@plain(frozen=True)
class Asked(Version):
    """What the owner asked for, with nothing taken from a source. A closed one was readable once."""

    state: AskedState
    request: Request
    pending_operation_id: str | None


@plain(frozen=True)
class PositionRef(Version):
    """Positions a later brief may cite. Holding one grants no approval."""

    group_id: str
    position_ids: tuple[str, ...]


@plain(frozen=True)
class Receipt:
    """The committed result of one operation. An exact retry returns the same one."""

    event_id: str
    revision: int
    run_id: str


@plain(frozen=True)
class Attempt:
    """The Jobs lease that produced a result."""

    job_uuid: str
    attempt_id: str
    completion_digest: str


@plain(frozen=True)
class Completion(Attempt):
    """A finished attempt and the exact staged result it may install."""

    candidate_digest: str


@plain(frozen=True)
class Reservation(Version):
    """One recorded owner request. The revision is the one its result may replace."""

    operation_id: str
    request: Request
    fingerprint: str
    expires: datetime
    job_uuid: str | None = None
    outcome: str | None = None
    failure: str | None = None
