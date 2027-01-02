"""One-hop exploration of retained paper identities, independent of monitoring."""

from __future__ import annotations

import math
import re
from collections.abc import Awaitable, Callable
from typing import Any

from ...Third_Party import firecrawl_research
from ...Third_Party.firecrawl_research import FirecrawlError

_RESOLVERS = {
    "arxiv": "https://arxiv.org/abs/{}",
    "doi": "https://doi.org/{}",
    "pmid": "https://pubmed.ncbi.nlm.nih.gov/{}/",
    "pmcid": "https://pmc.ncbi.nlm.nih.gov/articles/{}/",
}


def enabled() -> bool:
    """Report the exploration capability independently of the search catalog."""
    return firecrawl_research.enabled()


def _identity(kind: str, value: Any) -> str | None:
    """Validate resolver-safe identifiers and collapse arXiv revisions."""
    if not isinstance(value, str) or not value.isascii() or len(value) > 256:
        return None
    value = value.strip().lower()
    if kind == "arxiv":
        value = re.sub(r"v[1-9]\d*$", "", value)
        if re.fullmatch(r"\d{4}\.\d{4,5}|[a-z][a-z.-]*/\d{7}", value):
            return f"arxiv:{value}"
    elif kind == "doi":
        # Providers also return resolver URLs and prefixed identifiers alongside bare DOIs.
        value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value)
        if re.fullmatch(r"10\.\d{4,9}/[-._;()/:a-z0-9]+", value) and not {"", ".", ".."}.intersection(value.split("/")):
            return f"doi:{value}"
    elif kind == "pmid" and re.fullmatch(r"[1-9]\d{0,15}", value):
        return f"pmid:{value}"
    elif kind == "pmcid":
        value = value.removeprefix("pmc")
        if re.fullmatch(r"[1-9]\d{0,15}", value):
            return f"pmcid:PMC{value}"
    return None


def _identities(aliases: dict[str, Any]) -> list[str]:
    """Read scalar retained aliases or the provider's per-source arrays."""
    keys = []
    for kind in _RESOLVERS:
        values = aliases.get(kind)
        for value in values if isinstance(values, list) else [values]:
            if key := _identity(kind, value):
                keys.append(key)
    return keys


def seed_id(aliases: dict[str, Any]) -> str | None:
    """Prefer arXiv, DOI, PMID and PMCID in a fixed order."""
    return next(iter(_identities(aliases)), None)


def _candidate(row: Any) -> tuple[set[str], dict[str, Any] | None] | None:
    """Project public metadata only. Never forward arbitrary URLs or abstracts."""
    if not isinstance(row, dict):
        return None
    paper_id, title = row.get("paperId"), row.get("title")
    if not isinstance(paper_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", paper_id):
        return None
    ids = row.get("ids") or {}
    aliases = _identities(ids) if isinstance(ids, dict) else []
    primary = row.get("primaryId")
    if isinstance(primary, str):
        kind, _, value = primary.partition(":")
        if key := _identity(kind, value):
            aliases.insert(0, key)
    if not aliases:
        return set(), None
    if not isinstance(title, str) or not title.strip() or not title.isprintable():
        return {f"paper:{paper_id}", *aliases}, None
    kind, _, value = aliases[0].partition(":")
    score = row.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or abs(score) > 1e308 or not math.isfinite(score):
        score = None
    return {f"paper:{paper_id}", *aliases}, {
        "paper_id": paper_id,
        "primary_id": aliases[0],
        "title": title.strip()[:1024],
        "url": _RESOLVERS[kind].format(value),
        "score": score,
    }


def normalize_related(raw: dict[str, Any], aliases: dict[str, Any], *, limit: int) -> dict[str, Any]:
    """Keep the first ranked paper per connected alias group, excluding the seed."""
    rows, pool, partial = raw.get("results"), raw.get("poolSize"), raw.get("truncated")
    if (
        raw.get("success") is not True
        or not isinstance(rows, list)
        or len(rows) > 500
        or type(pool) is not int
        or not 0 <= pool <= 2**53 - 1
        or type(partial) is not bool
    ):
        raise ValueError("invalid_related_papers")

    # The seed occupies rank zero. A later bridge can merge earlier groups,
    # so apply the limit only after resolving the entire bounded response.
    groups: dict[int, set[str]] = {0: set(_identities(aliases))}
    ranked: dict[int, dict[str, Any]] = {}
    unlinked = 0
    candidates = []
    bridges = []
    for row in rows:
        candidate = _candidate(row)
        if candidate is None:
            partial = True
            continue
        keys, item = candidate
        if item is None:
            if keys:
                bridges.append(keys)
            else:
                unlinked += 1
            partial = True
            continue
        candidates.append((keys, item))

    # Process non-displayable rows last so they can join identity groups
    # without displacing a usable title or changing the provider's ranking.
    for rank, keys in enumerate([keys for keys, _ in candidates] + bridges, 1):
        matches = [index for index, seen in groups.items() if not keys.isdisjoint(seen)]
        if not matches:
            groups[rank] = keys
            if rank <= len(candidates):
                ranked[rank] = candidates[rank - 1][1]
            continue
        group = groups[matches[0]]
        group.update(keys)
        for duplicate in matches[1:]:
            group.update(groups.pop(duplicate))
            ranked.pop(duplicate, None)
    return {
        "unlinked_count": unlinked,
        "items": list(ranked.values())[:limit],
        "pool_size": pool,
        "truncated": partial or len(ranked) > limit,
    }


async def explore(
    aliases: dict[str, Any], *, revalidate: Callable[[], Awaitable[dict[str, str]]], mode: str, intent: str, limit: int
) -> dict[str, Any]:
    """Run one manual lookup. Keep unresolvable seeds distinct from successful empty results."""
    seed = seed_id(aliases)
    empty: dict[str, Any] = {"unlinked_count": 0, "seed_id": seed, "items": [], "pool_size": 0, "truncated": False}
    if not seed:
        return {**empty, "status": "unsupported_seed"}
    try:
        raw = await firecrawl_research.related_papers(seed_id=seed, mode=mode, intent=intent, limit=limit)
        known = await revalidate()
        return {"seed_id": seed, "status": "ok", **normalize_related(raw, {**known, **aliases}, limit=limit)}
    except FirecrawlError as exc:
        if exc.status_code != 404:
            raise
        await revalidate()
        return {**empty, "status": "not_indexed"}
    except ValueError:
        raise FirecrawlError(502) from None
