"""Compare frozen journal searches offline. See Docs/Design/Research_Radar_Journal_Coverage.md."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints

from Helper_Scripts.research_radar_coverage import paper_aliases
from tldw_Server_API.app.core.Research.discovery.monitoring import MonitoringQuery

Day = Annotated[date, BeforeValidator(MonitoringQuery.calendar_date)]
ISSN = Annotated[str, AfterValidator(MonitoringQuery.normalize_issn)]
Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Count = Annotated[int, Field(ge=0)]
BASELINE = {"arxiv", "openalex"}


class Input(BaseModel):
    """Only accept normalized evidence, never a provider response with extra content."""

    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


class Article(Input):
    """Observed stable identifiers. Missing evidence remains visible in the report."""

    ids: dict[str, str]
    issns: list[ISSN] = Field(default_factory=list)


class Reference(Article):
    """Independently verified paper. The first ISSN identifies its journal group."""

    issns: list[ISSN] = Field(min_length=1)
    discipline: Label
    publication: Day


class Attempt(Input):
    """One request, including failed pages and retries."""

    number: int = Field(gt=0)
    status: int = Field(ge=100, le=599)
    rows: list[Article]


class Search(Input):
    """One frozen UTC search day with a provider-reported total."""

    day: Day
    total: Count
    pages: list[Attempt]


class Capture(Input):
    """Normalized page evidence for one frozen search, in request order."""

    corpus: Label
    page_size: int = Field(gt=0)
    truncated: bool
    cost_micros: Count
    max_age_hours: Count
    searches: list[Search]


class Budget(Input):
    """Pre-agreed incremental limits in requests and millionths of the pilot currency."""

    requests: Count
    cost_micros: Count


class Pilot(Input):
    """Owner-local comparison, optionally including the candidate provider."""

    provenance: Literal["simulated", "captured"]
    corpus: Label
    start: Day
    end: Day
    works: dict[str, Reference] = Field(min_length=1)
    committed: list[str]
    doaj_budget: Budget | None = None
    captures: dict[str, Capture]


def _index(pilot: Pilot) -> dict[str, str]:
    """Require a unique work per stable alias and consistent journal grouping."""
    index: dict[str, str] = {}
    journals: dict[str, str] = {}
    for name, work in pilot.works.items():
        if not name.strip() or not pilot.start <= work.publication <= pilot.end:
            raise ValueError("invalid reference label or publication date")
        for issn in work.issns:
            if journals.setdefault(issn, work.issns[0]) != work.issns[0]:
                raise ValueError("inconsistent journal grouping")
        if not work.ids:
            raise ValueError("missing reference identifier")
        for alias in paper_aliases(work.ids):
            if alias in index:
                raise ValueError("shared reference identifier")
            index[alias] = name
    return index


def _articles(search: Search, page_size: int, warnings: set[str]) -> Iterator[Article]:
    """Check all attempts against the reported daily total, including the zero-hit case."""
    successful = 0
    for page in search.pages:
        if page.status != 200:
            warnings.add("rate_limited" if page.status == 429 else "failed_request")
            continue
        offset = successful * page_size
        successful += 1
        if page.number != successful or len(page.rows) != min(page_size, search.total - offset):
            warnings.add("invalid_page")
        yield from page.rows
    if successful != max(1, (search.total + page_size - 1) // page_size):
        warnings.add("page_count")


def _measure(provider: str, pilot: Pilot, index: dict[str, str]) -> dict[str, Any]:
    """Inspect the daily captures and count distinct, unambiguous known works."""
    capture = pilot.captures[provider]
    warnings = {"truncated"} if capture.truncated else set()
    dates = {search.day for search in capture.searches}
    if len(dates) != len(capture.searches) or any(not pilot.start <= day <= pilot.end for day in dates):
        raise ValueError("duplicate or out-of-window capture")
    if len(dates) != (pilot.end - pilot.start).days + 1:
        warnings.add("missing_days")
    observed: set[str] = set()
    missing = conflicts = 0
    for search in capture.searches:
        for row in _articles(search, capture.page_size, warnings):
            aliases = paper_aliases(row.ids)
            if not aliases or (provider == "doaj" and ("doi" not in row.ids or not row.issns)):
                missing += 1
                continue
            matches = {index[key] for key in aliases if key in index}
            if not matches:
                continue
            name = next(iter(matches))
            work = pilot.works[name]
            if (
                len(matches) > 1
                or any(key.partition(":")[0] in work.ids and key not in index for key in aliases)
                or (not set(row.issns).issubset(work.issns))
                or (provider == "doaj" and "doi" not in work.ids)
            ):
                conflicts += 1
                continue
            # An alias absent from the frozen reference may be the only ID
            # returned by another provider. Have the curator resolve it first.
            if not aliases.issubset(index):
                warnings.add("unverified_alias")
            observed.add(name)

    if missing:
        warnings.add("missing_identifiers")
    if conflicts:
        warnings.add("conflicting_identifiers")
    return {
        "observed": sorted(observed),
        "days": len(dates),
        "requests": sum(len(search.pages) for search in capture.searches),
        "cost_micros": capture.cost_micros,
        "max_age_hours": capture.max_age_hours,
        "missing_identifiers": missing,
        "conflicts": conflicts,
        "warnings": sorted(warnings),
    }


def compare(data: dict[str, Any]) -> dict[str, Any]:
    """Measure provisional gain and expose every reason to withhold provider review."""
    pilot = Pilot.model_validate(data)
    captures = pilot.captures
    if not BASELINE <= set(captures) <= BASELINE | {"doaj"} or any(c.corpus != pilot.corpus for c in captures.values()):
        raise ValueError("expected matched searches on one corpus")
    index = _index(pilot)
    providers = {key: _measure(key, pilot, index) for key in captures}
    baseline = set(providers["arxiv"]["observed"]) | set(providers["openalex"]["observed"])
    committed = set(pilot.committed)
    if not committed <= baseline:
        raise ValueError("committed works outside the captured baseline")
    candidate = providers.get("doaj")
    hits = set(candidate["observed"]) if candidate else set()
    blockers = [f"incomplete_{key}" for key, result in providers.items() if result["warnings"]]
    days = (pilot.end - pilot.start).days + 1
    disciplines = {work.discipline.casefold() for work in pilot.works.values()}
    if pilot.provenance == "simulated":
        blockers.append("simulated")
    if days < 30:
        blockers.append("short_pilot")
    if len(disciplines) < 2:
        blockers.append("single_discipline")
    if candidate is None:
        blockers.append("missing_doaj")
    else:
        budget = pilot.doaj_budget
        if budget is None:
            blockers.append("missing_budget")
        elif candidate["requests"] > budget.requests or candidate["cost_micros"] > budget.cost_micros:
            blockers.append("over_budget")
        if not hits - baseline:
            blockers.append("no_incremental_coverage")

    def summarize(known: set[str]) -> dict[str, Any]:
        """Use an identical denominator for the baseline and proposed provider union."""
        added = (known & hits) - baseline
        return {
            "known": len(known),
            "baseline_recall": len(known & baseline) / len(known),
            "combined_recall": len(known & (baseline | hits)) / len(known) if candidate else None,
            "incremental_recall": len(added) / len(known) if candidate else None,
            "baseline_misses": sorted(known - baseline),
            "pipeline_losses": sorted((known & baseline) - committed),
            "overlap": sorted(known & baseline & hits),
            "added": sorted(added),
            "unobserved": sorted(known - baseline - hits),
        }

    groups: dict[str, set[str]] = {}
    for name, work in pilot.works.items():
        groups.setdefault(work.issns[0], set()).add(name)
    return {
        "provenance": pilot.provenance,
        "corpus": pilot.corpus,
        "days": days,
        "disciplines": sorted(disciplines),
        "providers": providers,
        "overall": summarize(set(pilot.works)),
        "journals": {issn: summarize(names) for issn, names in groups.items()},
        "blockers": sorted(blockers),
        "ready_for_review": not blockers,
    }


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate JSON keys before a reference, attempt or budget is overwritten."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field")
    return result


def main(argv: list[str] | None = None) -> None:
    """Print deterministic JSON without sending searches or changing provider settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args(argv)
    try:
        report = compare(json.loads(args.bundle.read_text(encoding="utf-8"), object_pairs_hook=_unique_object))
    except (ValueError, OSError):
        parser.error("Invalid journal comparison. Check the bundle against the example and pilot instructions.")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
