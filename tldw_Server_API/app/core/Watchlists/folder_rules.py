"""Evaluate one validated Smart Folder rule over a retained reader entry."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from operator import ge, gt, le, lt
from time import monotonic
from typing import Any
from unicodedata import normalize
from uuid import UUID

from tldw_Server_API.app.api.v1.schemas.smart_folders import (
    UNAVAILABLE_FIELDS,
    Decision,
    Predicate,
    Rule,
    RuleNode,
    RuleReason,
    Semantic,
)
from tldw_Server_API.app.core.Watchlists.filters import _parse_iso

REGEX_TIMEOUT_SECONDS = 0.025
ENTRY_BUDGET_SECONDS = 0.100
_COMPARE = {"before": lt, "after": gt, "on_or_before": le, "on_or_after": ge}


def _fold(text: str) -> str:
    """Compare canonically equivalent Unicode text without regard to case."""
    return normalize("NFC", text).casefold()


def _has_tag(tags: Any, value: str) -> bool | None:
    """Distinguish an absent or damaged tag list from a known empty list."""
    if isinstance(tags, str):
        try:
            tags = json.loads(tags)
        except (ValueError, RecursionError):
            return None
    if not isinstance(tags, (list, tuple)) or not all(isinstance(tag, str) for tag in tags):
        return None
    target = _fold(value)
    return any(_fold(tag) == target for tag in tags)


def _match(predicate: Predicate, fields: Mapping[str, Any], remaining: float) -> bool | None:
    """Compare a known field, returning unknown for missing or malformed retained data."""
    field, op, expected = predicate.field, predicate.operator, predicate.value
    actual = fields.get(field)
    if field == "tags":
        return _has_tag(fields.get("tags_json", actual), expected)
    if field == "source_uid":
        try:
            return UUID(str(actual)) == UUID(expected)
        except ValueError:
            return None
    if field == "published_at":
        try:
            published = _parse_iso(str(actual))
        except OverflowError:
            # A valid RFC local time can fall outside datetime's range in UTC.
            return None
        return _COMPARE[op](published, predicate.instant) if published else None
    if not isinstance(actual, str) or not actual.strip():
        return None
    if op in {"regex", "phrase"}:
        text = normalize("NFC", actual) if op == "phrase" else actual
        return predicate.pattern.search(text, timeout=min(REGEX_TIMEOUT_SECONDS, remaining)) is not None
    text, value = _fold(actual), _fold(expected)
    if op == "contains":
        return value in text
    if op == "prefix":
        return text.startswith(value)
    if op == "suffix":
        return text.endswith(value)
    return text == value


def unit_direction(vector: Sequence[float]) -> tuple[float, ...]:
    """Normalize a finite, nonzero vector once for matching or grouping."""
    norm = math.hypot(*vector)
    if not 0 < norm < math.inf:
        raise ValueError("unavailable_vector")
    return tuple(value / norm for value in vector)


def direction_cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """Use one dot product and endpoint rule for unit directions in ranking and acceptance."""
    cosine = math.fsum(a * b for a, b in zip(left, right, strict=True))
    # Normalizing parallel unit directions can round a dot product just
    # inside either endpoint, even when both input vectors are identical.
    if abs(cosine) >= 1.0 - 2 * math.ulp(1.0):
        return math.copysign(1.0, cosine)
    return cosine


def score_topic(topic: Sequence[float], article: Sequence[float]) -> float:
    """Compute a finite cosine, rejecting missing or incompatible directions."""
    if not topic or len(topic) != len(article):
        raise ValueError("incompatible_vectors")
    return direction_cosine(unit_direction(topic), unit_direction(article))


def evaluate(rule: Rule, fields: Mapping[str, Any], scores: Mapping[str, float] | None = None) -> Decision:
    """Evaluate in order until conclusive. Deterministic rules never need scores or provider access."""
    deadline = monotonic() + ENTRY_BUDGET_SECONDS
    reasons: list[RuleReason] = []
    pending: list[str] = []
    indexes = {id(leaf): str(index) for index, leaf in enumerate(rule.topics)}

    def visit(node: RuleNode, path: tuple[int, ...]) -> bool | None:
        """Record only visited clauses and preserve unknown through negation."""
        if isinstance(node, Semantic):
            index = indexes[id(node)]
            score = scores.get(index) if scores else None
            reason = RuleReason(
                path=path, field="semantic", operator="similarity", truth=None, threshold=node.threshold
            )
            if score is None or not -1 <= score <= 1:
                pending.append(index)
                reason.issue = "unavailable"
            else:
                reason.score = score
                reason.truth = score >= node.threshold
            reasons.append(reason)
            return reason.truth
        if isinstance(node, Predicate):
            reason = RuleReason(path=path, field=node.field, operator=node.operator, truth=None)
            reasons.append(reason)
            remaining = deadline - monotonic()
            if node.field in UNAVAILABLE_FIELDS:
                reason.issue = "unavailable"
            elif remaining <= 0:
                reason.issue = "timeout"
            else:
                try:
                    truth = _match(node, fields, remaining)
                except TimeoutError:
                    reason.issue = "timeout"
                else:
                    if monotonic() >= deadline:
                        reason.issue = "timeout"
                    elif truth is None:
                        reason.issue = "missing"
                    else:
                        reason.truth = truth
            return reason.truth

        if node.operator == "not":
            child = visit(node.children[0], (*path, 0))
            return None if child is None else not child
        decisive = node.operator == "or"
        boundary = len(pending)
        result: bool | None = not decisive
        for index, branch in enumerate(node.children):
            truth = visit(branch, (*path, index))
            if truth is decisive:
                del pending[boundary:]
                return truth
            if truth is None:
                result = None
        return result

    return Decision(truth=visit(rule.root, ()), reasons=reasons, pending=pending)
