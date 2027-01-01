# Phase 7A: Preserve content-page filtering while moving its owner

TASK-16424 | Design only | [Implementation plan](../plans/2026-12-11-web-scraping-phase-7a-content-page.md)

## Decision

Move `is_content_page(url: str) -> bool` unchanged from
[Article_Extractor_Lib.py](../../../tldw_Server_API/app/core/Web_Scraping/Article_Extractor_Lib.py)
to [filters.py](../../../tldw_Server_API/app/core/Web_Scraping/filters.py), immediately
after `URLPatternFilter`. This is a synchronous URL heuristic, not a fetch,
an authorization decision or an analyzer. Its three dependencies already live
there. A new crawl module would split the predicate from its dependencies;
keeping the implementation in the article library would retain two unnecessary
consumer dependencies.

## Behavior and compatibility

- Keep the complete exclusion list and a fresh `FilterChain` per call.
  `ContentTypeFilter` examines the parsed path and rejects unknown extensions;
  `URLPatternFilter` checks case-insensitive substrings across the original URL,
  including the host, query and fragment. Preserve order, short-circuiting,
  existing false positives, relative paths, empty inputs and exception behavior.
  Do not normalize, validate, cache or add I/O.
- Import the function directly in the article library before any default
  argument uses it. Both paths must return the same callable. Preserve the
  `scrape_and_convert_with_filter` default, filtered sitemap call, and imports of
  `FilterChain`, `ContentTypeFilter` and `URLPatternFilter`: a separate deprecated
  helper still uses them. No forwarding function or reverse import.
- The defining module changes. Compare resolved annotations, parameter kinds
  and defaults, not the raw annotation representation: `filters.py` postpones
  annotation evaluation. Check for consumers relying on module metadata or
  patching the old filter classes before moving. Stop for review if found.
- In [Watchlists](../../../tldw_Server_API/app/core/Watchlists/fetchers.py),
  keep the import inside `fetch_site_top_links` after the early exits and
  tenant check, within the existing try block. Preserve sitemap callbacks and
  HTML fallback filtering. In the [enhanced service](../../../tldw_Server_API/app/services/enhanced_web_scraping_service.py),
  retain module-level binding and all filter uses, including the path-depth
  condition. Only the two import sources change.

## Boundaries and acceptance

The pre-scrape analyzer stays unchanged: no edits to preflight, its compatibility
paths, configuration, defaults, advice precedence, result projection or invocation.
Do not change crawl order, limits, robots or egress checks, extraction, RAG,
either WebSearch path, or unrelated wrappers. No new runtime modules or dependencies.

Characterize the original callable first. Require both imports and the bound
default to agree with the frozen examples. Replace both legacy consumer exceptions
with positive canonical import checks and retain alias detection. Regenerate both
inventory files with the existing generator; it tracks the old module, **not**
`filters.py`. Disappearing rows alone cannot establish a correct migration.
Review any additional test rows and location shifts. Run the focused consumer,
crawl, preflight and inventory regressions before landing. Revert the isolated
migration and its inventory together if behavior diverges.

**ADR check:** ADR required: no. [ADR-105](../../ADR/105-web-scraping-crawl-and-process-local-job-ownership.md)
continues to govern crawl ownership. The existing callback and public API remain intact.
