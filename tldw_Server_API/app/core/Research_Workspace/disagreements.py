"""Pure pair rules for the private Disagreement Explorer. Nothing here reads, stores or calls a model."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, fields
from itertools import combinations, islice
from typing import Literal

from .claim_ledger import Passage

Label = Literal["direct_conflict", "context_difference", "unresolved", "agreement"]
# Why a scope value is missing: the text does not give it, the check refused it, or no check was possible.
Gap = Literal["not_stated", "not_confirmed", "not_checked"]
DIRECTIONS = ("increase", "decrease", "no_change", "yes", "no", "unknown")
NOT_APPLICABLE = "not applicable"
VERIFIED = "verified"
# The values of RAG's VerificationStatus; a test keeps them equal. Importing it here would load the RAG package and,
# through it, the database code that imports this module.
STATUSES = frozenset(
    {
        VERIFIED,
        "citation_not_found",
        "misquoted",
        "misleading",
        "hallucination",
        "unverified",
        "numerical_error",
        "refuted",
        "contested",
    }
)
MAX_PAIRS = 500
_OPPOSITES = ({"increase", "decrease"}, {"yes", "no"})


@dataclass(frozen=True)
class Scope:
    """What a finding covers. None is unknown, which is different from NOT_APPLICABLE."""

    population: str | None = None
    setting: str | None = None
    period: str | None = None
    comparator: str | None = None
    measure: str | None = None
    unit: str | None = None
    denominator: str | None = None
    definition: str | None = None
    method: str | None = None


DIMENSIONS = tuple(f.name for f in fields(Scope))


@dataclass(frozen=True)
class Position:
    """One finding attributed to one selected source. The ID is bookkeeping, never evidence.

    A checked position keeps only confirmed scope. scope_passages names the passages behind each value, and
    scope_gaps says why each other one is unknown.
    """

    id: str
    source_id: str
    proposition: str
    assertion: str
    direction: str
    scope: Scope
    status: str
    passages: tuple[Passage, ...] = ()
    magnitude: str | None = None
    limitations: str | None = None
    scope_passages: tuple[tuple[str, tuple[Passage, ...]], ...] = ()
    scope_gaps: tuple[tuple[str, Gap], ...] = ()


@dataclass(frozen=True)
class Wording:
    """What the model answered about the open details of two findings. Any detail in neither list stays open.

    A pair without a Wording got no answer.
    """

    position_ids: tuple[str, str]
    same: tuple[str, ...] = ()
    different: tuple[str, ...] = ()


@dataclass(frozen=True)
class Relation:
    """A checked pair. Tags are known differences. Unknown lists missing scope, which a conflict or agreement can have
    too if neither source states it. Show it as a warning there. Settled lists details that count as equal only because
    the model said so. Show them too, because that answer can be wrong."""

    label: Label
    tags: tuple[str, ...]
    unknown: tuple[str, ...]
    explanation: str
    position_ids: tuple[str, str]
    settled: tuple[str, ...] = ()


@dataclass(frozen=True)
class Relations:
    """Compared pairs and the number left unchecked by the pair limit."""

    relations: tuple[Relation, ...]
    skipped: int


def classify(*, grounded: bool, differences: tuple[str, ...], unknown: tuple[str, ...], opposite: bool | None) -> Label:
    """Known differences outrank unknown scope. Pass only the unknown details that must block a conflict."""
    if not grounded:
        return "unresolved"
    if differences:
        return "context_difference"
    if unknown or opposite is None:
        return "unresolved"
    return "direct_conflict" if opposite else "agreement"


def _exact_text(value: str) -> str:
    return re.sub(r"\s*(?:\bper ?cent\b|%)", "%", " ".join(value.split()), flags=re.IGNORECASE)


def _same_text(value: str) -> str:
    return _exact_text(value).casefold()


def _proven(position: Position, name: str) -> str | None:
    """A scope value counts only with a passage from its own source, or when the owner ruled it out."""
    value: str | None = getattr(position.scope, name)
    refs = dict(position.scope_passages).get(name, ())
    proven = value == NOT_APPLICABLE or (refs and all(ref.source_id == position.source_id for ref in refs))
    return value if proven else None


def _left_out(position: Position, name: str) -> bool:
    """The source was read whole and does not give this detail. A refused or missing check does not show that."""
    return dict(position.scope_gaps).get(name) == "not_stated"


def is_supported(position: Position) -> bool:
    """A verified finding with passages from its own source only."""
    return (
        position.status == VERIFIED
        and bool(position.passages)
        and all(ref.source_id == position.source_id for ref in position.passages)
    )


def _opposite(left: Position, right: Position) -> bool | None:
    """Two rises of unknown or different size are not agreement about how much."""
    pair = {left.direction, right.direction}
    if pair in _OPPOSITES:
        return True
    if len(pair) > 1 or "unknown" in pair:
        return None
    if pair <= {"yes", "no", "no_change"}:
        return False
    same_size = left.magnitude and right.magnitude and _exact_text(left.magnitude) == _exact_text(right.magnitude)
    return False if same_size else None


def _needless(left: Position, right: Position) -> set[str]:
    """A yes or no answer has no unit or denominator (D3), so their absence leaves nothing open."""
    return {"unit", "denominator"} if {left.direction, right.direction} <= {"yes", "no"} else set()


def open_details(left: Position, right: Position) -> tuple[str, ...]:
    """Details that the values alone cannot settle: known in different words, or listed for one finding only.

    A refused or missing check is not open. That source may give another value, which the question would not show.
    """
    needless = _needless(left, right)

    def is_open(name: str) -> bool:
        a, b = _proven(left, name), _proven(right, name)
        if a is None or b is None:
            return a is not b and name not in needless and _left_out(left if a is None else right, name)
        return _same_text(a) != _same_text(b)

    return tuple(filter(is_open, DIMENSIONS))


def _never_same(name: str, a: str | None, b: str | None) -> bool:
    """No verdict makes two different years equal, or two units that differ only in case, such as mW h and MWh."""
    years, others = (set(re.findall(r"(?<!\d)(?:1[5-9]|20)\d\d(?!\d)", value or "")) for value in (a, b))
    if years and others and not years & others:
        return True
    first, second = (re.sub(r"[\W_]", "", _exact_text(value or "")) for value in (a, b))
    return name == "unit" and first != second and first.casefold() == second.casefold()


def compare(left: Position, right: Position, wording: Wording | None = None) -> Relation:
    """Label one pair. The result does not depend on argument order.

    `wording` answers for the open details. Without an answer such a detail blocks.

    A detail that neither source states is only a warning (TASK-17734). One that a single source states still blocks:
    "use fell by 5%" may be about any building, so it cannot contradict a rise in building R.
    """
    differences: list[str] = []
    unknown: list[str] = []
    left_out: list[str] = []
    settled: list[str] = []
    alike = False
    asked, needless = open_details(left, right), _needless(left, right)
    for name in DIMENSIONS:
        a, b = _proven(left, name), _proven(right, name)
        if name in asked:
            if wording and name in wording.same and not _never_same(name, a, b):
                settled.append(name)
                alike = alike or (a is not None and b is not None)
            else:
                (differences if wording and name in wording.different else unknown).append(name)
        elif a is None or b is None:
            if name not in needless:
                (left_out if _left_out(left, name) and _left_out(right, name) else unknown).append(name)
        elif name == "unit" and _exact_text(a) != _exact_text(b):
            unknown.append(name)  # mW and MW are a billion apart, but "Percent" is only a spelling.
        elif a != NOT_APPLICABLE:
            alike = True
    # If the texts share no stated detail, nothing shows that both findings are about the same thing. That holds
    # too when a verdict settled every detail that a single source states.
    blocked = bool(unknown or not alike)
    opposite = _opposite(left, right)
    if left.source_id == right.source_id:
        reason = "same_source"
    elif left.proposition != right.proposition:
        reason = "different_question"
    elif not (is_supported(left) and is_supported(right)):
        reason = "unsupported"
    elif differences:
        reason = "scope_differs"
    elif blocked:
        reason = "not_compared" if asked and wording is None else "scope_unknown"
    elif opposite is None:
        reason = "direction_unclear"
    else:
        reason = "opposite_findings" if opposite else "compatible_findings"
    tags, missing = tuple(sorted(differences)), tuple(sorted((*unknown, *left_out)))
    return Relation(
        label=classify(
            grounded=reason not in {"same_source", "different_question", "unsupported"},
            differences=tags,
            # With no common ground and nothing left to ask, what is unknown is whether the two belong together.
            unknown=(missing or ("subject",)) if blocked else (),
            opposite=opposite,
        ),
        tags=tags,
        unknown=missing,
        explanation=reason,
        position_ids=pair_key(left, right),
        settled=tuple(sorted(settled)),
    )


def comparable_pairs(positions: tuple[Position, ...]) -> Iterator[tuple[Position, Position]]:
    """Every same-question pair from different sources, supported findings first.

    A pair limit then drops pairs that could only be unresolved.
    """
    ranked = sorted(positions, key=lambda p: not is_supported(p))
    return ((a, b) for a, b in combinations(ranked, 2) if a.source_id != b.source_id and a.proposition == b.proposition)


def pair_key(left: Position, right: Position) -> tuple[str, str]:
    """One name for a pair, whichever finding comes first."""
    return (left.id, right.id) if left.id < right.id else (right.id, left.id)


def relate(positions: tuple[Position, ...], wordings: tuple[Wording, ...] = (), *, limit: int = MAX_PAIRS) -> Relations:
    """Compare the pairs. One conflict never spreads to a group."""
    said = {wording.position_ids: wording for wording in wordings}
    pairs = comparable_pairs(positions)
    checked = tuple(compare(a, b, said.get(pair_key(a, b))) for a, b in islice(pairs, limit))
    return Relations(checked, sum(1 for _ in pairs))
