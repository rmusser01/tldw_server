# Phase 7B: Move should_scrape_url without changing URL selection

TASK-16438 | Design for review

## Decision

Move the deprecated `should_scrape_url(url: str) -> bool` implementation
unchanged from [Article_Extractor_Lib.py](../../../tldw_Server_API/app/core/Web_Scraping/Article_Extractor_Lib.py)
to [filters.py](../../../tldw_Server_API/app/core/Web_Scraping/filters.py)
beside `is_content_page`. This keeps URL selection with the filters it uses
and reduces the legacy module's responsibilities. No in-repository caller
was found, but the legacy import must keep working for external callers.

## Approaches

1. **Selected: independent move.** Keep the duplicated exclusion list local
   to each predicate. This makes the move easy to verify and leaves Phase 7A
   unchanged.
2. A shared exclusion constant would reduce duplication but couple future
   changes to both predicates.
3. A shared filter factory would centralize construction but introduce an
   unnecessary abstraction for two short, distinct rules.

## Compatibility

Directly re-export the same callable from the article library. Retain its
existing filter class exports, the deprecation docstring and the resolved
signature. Do not introduce a warning. The defining module changes and
`filters.py` postpones annotations. Check for reliance on module metadata or
patches of the legacy filter bindings before moving; stop for review if found.

Build a fresh chain per call. Check the path extension first, then apply
case-insensitive substring matching to the original URL. Exclusions win.
Require at least one of `/article/`, `/post/` or `/blog/`. Do not normalize,
validate or replace the predicate with `is_content_page`.

## Acceptance

Freeze behavior against the original function before moving it. Verify both
import paths against those expectations, including all three includes, every
exclusion on an otherwise accepted URL, unknown and rejected extensions,
relative paths, empty and malformed inputs, and existing exceptions.

| Input | should_scrape_url | is_content_page |
| --- | --- | --- |
| `/news/story` | false | true |
| `/BLOG/story.html` | true | true |
| `/news/story?next=/post/item` | true | true |
| `/news/story#/article/item` | true | true |
| `/blog/story?next=login` | false | false |
| `/blog/story.unknown` | false | false |

Verify callable identity, resolved type hints and both import orders. Keep
Phase 7A's bound default and consumer tests green. Check inventory output
for drift and run preflight regressions. No changes to the pre-scrape
analyzer, configuration, advice precedence, result handling, crawling,
consumers, WebSearch or RAG. No new dependencies or runtime modules.

**ADR check:** ADR required: no. [ADR-105](../../ADR/105-web-scraping-crawl-and-process-local-job-ownership.md)
continues to govern crawl ownership. The public filter contract is unchanged.
