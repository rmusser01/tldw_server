"""Pure pair rules for the private Disagreement Explorer. Nothing here reads, stores or calls a model."""

from __future__ import annotations

from dataclasses import dataclass, fields
from itertools import combinations
from typing import Literal

from ..RAG.rag_service.types import VerificationStatus
from .claim_ledger import Passage

Label = Literal["direct_conflict", "context_difference", "unresolved", "agreement"]
DIRECTIONS = ("increase", "decrease", "no_change", "yes", "no", "unknown")
NOT_APPLICABLE = "not applicable"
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

    A checked position keeps only confirmed scope. scope_passages names the passages behind each value.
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


@dataclass(frozen=True)
class Relation:
    """A checked pair. Tags are known differences and unknown lists missing scope."""

    label: Label
    tags: tuple[str, ...]
    unknown: tuple[str, ...]
    explanation: str
    position_ids: tuple[str, str]


@dataclass(frozen=True)
class Relations:
    """Compared pairs and the number left unchecked by the pair limit."""

    relations: tuple[Relation, ...]
    skipped: int


def classify(
    *, grounded: bool, differences: tuple[str, ...], unknown: tuple[str, ...], opposite: bool | None
) -> Label:
    """Known differences outrank unknown scope. Uncertainty never becomes a conflict."""
    if not grounded:
        return "unresolved"
    if differences:
        return "context_difference"
    if unknown or opposite is None:
        return "unresolved"
    return "direct_conflict" if opposite else "agreement"


def _same_text(value: str) -> str:
    return " ".join(value.casefold().split())


def is_supported(position: Position) -> bool:
    """A verified finding with passages from its own source only."""
    return (
        position.status == VerificationStatus.VERIFIED.value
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
    same_size = left.magnitude and right.magnitude and _same_text(left.magnitude) == _same_text(right.magnitude)
    return False if same_size else None


def compare(left: Position, right: Position) -> Relation:
    """Label one pair. The result does not depend on argument order."""
    differences, unknown = [], []
    for name in DIMENSIONS:
        a, b = getattr(left.scope, name), getattr(right.scope, name)
        if a is None or b is None:
            unknown.append(name)
        elif _same_text(a) != _same_text(b):
            differences.append(name)
    opposite = _opposite(left, right)
    if left.source_id == right.source_id:
        reason = "same_source"
    elif left.proposition != right.proposition:
        reason = "different_question"
    elif not (is_supported(left) and is_supported(right)):
        reason = "unsupported"
    elif differences:
        reason = "scope_differs"
    elif unknown:
        reason = "scope_unknown"
    elif opposite is None:
        reason = "direction_unclear"
    else:
        reason = "opposite_findings" if opposite else "compatible_findings"
    first, second = sorted((left.id, right.id))
    tags, missing = tuple(sorted(differences)), tuple(sorted(unknown))
    return Relation(
        label=classify(
            grounded=reason not in {"same_source", "different_question", "unsupported"},
            differences=tags,
            unknown=missing,
            opposite=opposite,
        ),
        tags=tags,
        unknown=missing,
        explanation=reason,
        position_ids=(first, second),
    )


def relate(positions: tuple[Position, ...], *, limit: int = MAX_PAIRS) -> Relations:
    """Compare every same-question pair from different sources. One conflict never spreads to a group."""
    # Supported findings first, so the pair limit drops pairs that could only be unresolved.
    positions = tuple(sorted(positions, key=lambda p: not is_supported(p)))
    pairs = [
        (a, b)
        for a, b in combinations(positions, 2)
        if a.source_id != b.source_id and a.proposition == b.proposition
    ]
    return Relations(tuple(compare(a, b) for a, b in pairs[:limit]), max(0, len(pairs) - limit))
