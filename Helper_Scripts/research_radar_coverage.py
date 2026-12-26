"""Compare frozen Radar paper search captures offline. See Docs/Runbooks/research_radar_coverage.md."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt

from tldw_Server_API.app.core.Research.discovery.exploration import seed_id

PROVIDERS = {"openalex", "arxiv", "firecrawl"}


class _Input(BaseModel):
    """Reject misspelled fields in manually prepared captures."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class Work(_Input):
    """Curated work and publication day independent of the search results."""

    ids: dict[str, str] = Field(min_length=1)
    publication: date
    biomedical_preprint: StrictBool = False


class Hit(_Input):
    """Keep search metadata dates distinct from a reported publication day."""

    ids: dict[str, str]
    publication: date | None = None
    created: date | None = None
    updated: date | None = None


class Page(_Input):
    """One captured page with rows in original rank order."""

    number: StrictInt = Field(gt=0)
    rows: list[Hit]


class Capture(_Input):
    """A single provider search against the common corpus."""

    corpus: str = Field(min_length=1)
    expected_pages: StrictInt = Field(gt=0, le=100000)
    truncated: StrictBool
    date_basis: Literal["publication", "created", "updated", "unknown"]
    rank_limit: StrictInt | None = Field(default=None, gt=0)
    pages: list[Page]


class Bundle(_Input):
    """All inputs required to reproduce a comparison."""

    provenance: Literal["simulated", "captured"]
    corpus: str = Field(min_length=1)
    works: dict[str, Work] = Field(min_length=1)
    captures: dict[str, Capture]


def paper_aliases(ids: dict[str, str]) -> set[str]:
    """Apply Radar's stable identifier rules to each supplied alias."""
    keys = set()
    for kind, value in ids.items():
        key = seed_id({kind: value})
        if not key:
            raise ValueError("invalid or unsupported paper identifier")
        keys.add(key)
    return keys


def _score(capture: Capture, works: dict[str, Work], index: dict[str, str]) -> tuple[set[str], dict[str, Any]]:
    """Count distinct confirmed identities even when a window cannot be verified."""
    pages = {page.number for page in capture.pages}
    expected = set(range(1, capture.expected_pages + 1))
    if len(pages) != len(capture.pages) or not pages <= expected:
        raise ValueError("duplicate or unexpected page")
    rows = [row for page in capture.pages for row in page.rows]
    warnings = []
    if expected - pages:
        warnings.append("missing_pages")
    if any(not row.ids for row in rows):
        warnings.append("unidentified_rows")
    if capture.truncated:
        warnings.append("truncated")
    if capture.rank_limit is not None:
        if len(rows) > capture.rank_limit:
            raise ValueError("rows exceed declared rank limit")
        warnings.append("rank_limit_reached" if len(rows) == capture.rank_limit else "ranked_search")
    if capture.date_basis != "publication":
        warnings.append("non_publication_date")

    observed = set()
    conflicts = mismatches = missing = 0
    for hit in rows:
        missing += hit.publication is None
        aliases = paper_aliases(hit.ids)
        matches = {index[key] for key in aliases if key in index}
        if not matches:
            continue
        name = next(iter(matches))
        work = works[name]
        if len(matches) != 1 or any(key.partition(":")[0] in work.ids and key not in index for key in aliases):
            conflicts += 1
            continue
        observed.add(name)
        mismatches += hit.publication is not None and hit.publication != work.publication
    if missing or mismatches:
        warnings.append("unverified_publication")
    if conflicts:
        warnings.append("conflicting_identifiers")
    return observed, {
        "complete": not warnings,
        "warnings": warnings,
        "missing_pages": sorted(expected - pages),
        "rank_limit": capture.rank_limit,
        "date_basis": capture.date_basis,
        "missing_publication": missing,
        "publication_mismatch": mismatches,
        "conflicts": conflicts,
        "observed": sorted(observed),
        "recall": len(observed) / len(works),
    }


def compare(data: dict[str, Any]) -> dict[str, Any]:
    """Measure observed Firecrawl gain over the OpenAlex and arXiv union."""
    bundle = Bundle.model_validate(data)
    if set(bundle.captures) != PROVIDERS or any(c.corpus != bundle.corpus for c in bundle.captures.values()):
        raise ValueError("expected three captures on the same corpus")
    if bundle.captures["firecrawl"].rank_limit is None:
        raise ValueError("Firecrawl requires a rank limit")
    index = {}
    for name, work in bundle.works.items():
        for alias in paper_aliases(work.ids):
            if alias in index:
                raise ValueError("shared identifier in frozen corpus")
            index[alias] = name

    observed, providers = {}, {}
    for provider, capture in bundle.captures.items():
        observed[provider], providers[provider] = _score(capture, bundle.works, index)
    for provider, hits in observed.items():
        providers[provider]["unique"] = sorted(hits.difference(*(observed[p] for p in PROVIDERS - {provider})))
    baseline = observed["openalex"] | observed["arxiv"]
    combined = baseline | observed["firecrawl"]

    def summarize(known: set[str]) -> dict[str, Any]:
        """Use the same denominator for both comparisons."""
        return {
            "known": len(known),
            "baseline_recall": len(known & baseline) / len(known),
            "combined_recall": len(known & combined) / len(known),
            "incremental_recall": len(known & (combined - baseline)) / len(known),
            "unobserved": sorted(known - combined),
        }

    biomedical = {name for name, work in bundle.works.items() if work.biomedical_preprint}
    return {
        "provenance": bundle.provenance,
        "corpus": bundle.corpus,
        "providers": providers,
        "overall": summarize(set(bundle.works)),
        "biomedical_preprints": summarize(biomedical) if biomedical else None,
    }


def main(argv: list[str] | None = None) -> None:
    """Write one deterministic JSON report without updating any monitor."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args(argv)
    try:
        report = compare(json.loads(args.bundle.read_text(encoding="utf-8")))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
