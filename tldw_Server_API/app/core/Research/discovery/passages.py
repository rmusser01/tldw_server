"""Rank exact local text windows and bound unverified Research Index passages."""

from __future__ import annotations

import heapq
import math
import re
from collections.abc import Iterator
from typing import Any

from ...Third_Party import firecrawl_research
from ...Third_Party.firecrawl_research import FirecrawlError
from .exploration import _identities, seed_id

MAX_EXCERPT = 480
MAX_PASSAGES = 4
_WORD = re.compile(r"[^\W_]+")
_FILLER = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    ]
)


def local_spans(text: str, question: str) -> tuple[list[tuple[int, int]], bool]:
    """Prefer distinct question terms, breaking ties by the original Unicode offset."""
    terms = set(_WORD.findall(question.casefold())) - _FILLER
    if not terms:
        return [], False
    top = heapq.nsmallest(MAX_PASSAGES + 1, _windows(text, terms))
    return [(start, end) for _, start, end in top[:MAX_PASSAGES]], len(top) > MAX_PASSAGES


def _windows(text: str, terms: set[str]) -> Iterator[tuple[int, int, int]]:
    """Stream scored windows so memory stays bounded even for many short lines."""
    for line in re.finditer(r"[^\r\n]+", text):
        start, stop = line.span()
        while start < stop:
            end = min(stop, start + MAX_EXCERPT)
            if end < stop:
                space = text.rfind(" ", start + MAX_EXCERPT // 2, end)
                if space != -1:
                    end = space
            window = text[start:end]
            score = len(terms.intersection(_WORD.findall(window.casefold())))
            if score:
                left = start + len(window) - len(window.lstrip())
                right = start + len(window.rstrip())
                yield -score, left, right
            start = end


def _leads(raw: dict[str, Any], seed: str, question: str, aliases: dict[str, Any]) -> dict[str, Any]:
    """Require a matching paper and query. A provider rank is never a source locator."""
    paper, key, rows = raw.get("paper"), raw.get("paperId"), raw.get("passages")
    if (
        raw.get("success") is not True
        or not isinstance(key, str)
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", key)
        or not isinstance(paper, dict)
        or paper.get("paperId") != key
        or raw.get("query") != question
        or not isinstance(rows, list)
    ):
        raise FirecrawlError(502)
    ids = paper.get("ids")
    if ids is None:
        return {"status": "unavailable", "items": []}
    returned = _identities(ids) if isinstance(ids, dict) else []
    known = {value.partition(":")[0]: value for value in _identities(aliases)}
    if seed not in returned or any(known.get(value.partition(":")[0], value) != value for value in returned):
        raise FirecrawlError(502)

    items = []
    seen = set()
    truncated = len(rows) > MAX_PASSAGES
    for rank, row in enumerate(rows[:MAX_PASSAGES], 1):
        excerpt = row.get("text") if isinstance(row, dict) else None
        score = row.get("score") if isinstance(row, dict) else None
        if (
            not isinstance(excerpt, str)
            or not excerpt.strip()
            or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff]", excerpt)
            or isinstance(score, bool)
            or not isinstance(score, (int, float))
            or abs(score) > 1e308
            or not math.isfinite(score)
        ):
            truncated = True
            continue
        excerpt = excerpt.strip()
        truncated |= len(excerpt) > MAX_EXCERPT
        excerpt = excerpt[:MAX_EXCERPT]
        if excerpt not in seen:
            items.append({"rank": rank, "verified": False, "excerpt": excerpt})
            seen.add(excerpt)
    if rows and not items:
        raise FirecrawlError(502)
    return {"paper_id": key, "status": "ok" if items else "no_match", "items": items, "truncated": truncated}


async def external(aliases: dict[str, Any], question: str) -> dict[str, Any]:
    """Request leads for the displayed observation only, without automatic fallback."""
    seed = seed_id(aliases)
    if not seed:
        return {"status": "unavailable", "items": []}
    try:
        raw = await firecrawl_research.read_paper(seed_id=seed, question=question, limit=MAX_PASSAGES)
        return {"seed_id": seed, **_leads(raw, seed, question, aliases)}
    except FirecrawlError as exc:
        if exc.status_code != 404:
            raise
        return {"seed_id": seed, "status": "unavailable", "items": []}
