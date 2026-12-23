"""Validate catalog restrictions before dispatch and filter only the requested result page."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date, datetime, timezone
from typing import Any, TypeVar

from .._base import BaseAdapterConfig
from ._config import (
    ArxivSearchConfig,
    GoogleScholarSearchConfig,
    PatentSearchConfig,
    PubmedSearchConfig,
    SemanticScholarSearchConfig,
)

_Options = TypeVar("_Options", bound=BaseAdapterConfig)


class UnsupportedFilter(ValueError):
    """A provider cannot honor this restriction."""


def validate(model: type[_Options], config: dict[str, Any]) -> _Options:
    """Validate search options while leaving step timeouts to workflow execution."""
    options: _Options = model.model_validate({k: v for k, v in config.items() if k != "timeout_seconds"})
    allowed = {"database"} if model is PatentSearchConfig else set()
    if set(options.model_extra or {}) - allowed:
        raise UnsupportedFilter("Unknown search filter")
    return options


def _years(value: str) -> tuple[int, int]:
    """Parse the two inclusive year formats used by catalog steps."""
    match = re.fullmatch(r"(\d{4})[:-](\d{4})", value.strip())
    if not match:
        raise ValueError("Expected a year range")
    start, end = map(int, match.groups())
    if not 1 <= start <= end:
        raise ValueError("Invalid year range")
    return start, end


def _day(value: str | None, default: date) -> date:
    if value is None:
        return default
    day = date.fromisoformat(value)
    if value != day.isoformat():
        raise ValueError("Expected YYYY-MM-DD")
    return day


def arxiv_predicate(options: ArxivSearchConfig) -> Callable[[Any], bool]:
    """Apply inclusive UTC publication dates and match any selected category."""
    start = _day(options.start_date, date.min)
    end = _day(options.end_date, date.max)
    categories = {name.strip() for name in options.categories or ()}
    if start > end or "" in categories:
        raise ValueError("Invalid arXiv filter")

    def matches(result: Any) -> bool:
        if categories and categories.isdisjoint(result.categories or ()):
            return False
        if options.start_date or options.end_date:
            stamp: datetime | None = result.published
            if not stamp:
                return False
            if stamp.tzinfo:
                stamp = stamp.astimezone(timezone.utc)
            return start <= stamp.date() <= end
        return True

    return matches


def pubmed_params(options: PubmedSearchConfig, query: str) -> dict[str, str]:
    """Group publication types with OR and intersect with the original term and date."""
    terms = []
    if options.date_range is not None:
        start, end = _years(options.date_range)
        terms.append(f"{start:04d}:{end:04d}[dp]")
    if options.article_types:
        articles = []
        for name in options.article_types:
            if not re.fullmatch(r"[\w ,.'()/-]+", name) or not name.strip():
                raise ValueError("Invalid publication type")
            articles.append(f'"{name.strip()}"[pt]')
        terms.append("(" + " OR ".join(articles) + ")")
    term = " AND ".join([f"({query})", *terms]) if terms else query
    return {"term": term, "sort": "pub date" if options.sort_by == "date" else "relevance"}


def semantic_predicate(options: SemanticScholarSearchConfig) -> tuple[list[str], Callable[[dict[str, Any]], bool]]:
    """Request the evidence needed to verify each restriction, even with custom fields."""
    years = _years(options.year_range) if options.year_range is not None else None
    venue = options.venue.strip().casefold() if options.venue is not None else None
    if venue == "":
        raise ValueError("Empty venue")
    required = []
    if years:
        required.append("year")
    if venue:
        required.append("venue")
    if options.open_access is not None:
        required.append("isOpenAccess")

    def matches(paper: dict[str, Any]) -> bool:
        year = paper.get("year")
        if years and (not isinstance(year, int) or not years[0] <= year <= years[1]):
            return False
        if venue and (paper.get("venue") or "").strip().casefold() != venue:
            return False
        return options.open_access is None or paper.get("isOpenAccess") is options.open_access

    return required, matches


def scholar_kwargs(options: GoogleScholarSearchConfig) -> dict[str, Any]:
    """Forward only requested options to the optional scholarly SDK."""
    start, end = options.year_from, options.year_to
    if not 1 <= (start if start is not None else 1) <= (end if end is not None else 9999) <= 9999:
        raise ValueError("Invalid years")
    kwargs: dict[str, Any] = {}
    if start is not None:
        kwargs["year_low"] = start
    if end is not None:
        kwargs["year_high"] = end
    if options.sort_by_date:
        kwargs["sort_by"] = "date"
    return kwargs


def patent_predicate(options: PatentSearchConfig) -> Callable[[dict[str, Any]], bool]:
    """Use the publication authority and year. The returned records lack reliable CPC data."""
    if options.classification is not None or getattr(options, "database", "google_patents") != "google_patents":
        raise UnsupportedFilter("Unsupported patent search option")
    prefix = {"USPTO": "US", "EPO": "EP", "WIPO": "WO"}.get(options.patent_office or "all")
    years = _years(options.date_range) if options.date_range is not None else None

    def matches(patent: dict[str, Any]) -> bool:
        if prefix and not (patent.get("publication_number") or "").upper().startswith(prefix):
            return False
        if years:
            year = str(patent.get("publication_date") or "")[:4]
            return len(year) == 4 and year.isdecimal() and years[0] <= int(year) <= years[1]
        return True

    return matches
