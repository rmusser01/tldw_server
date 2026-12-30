# Web_Scraping

This package owns governed web acquisition, article extraction, crawl-oriented
scraping, and multi-provider web search.

See the [Web Scraping architecture](../../../../Docs/Design/WebScraping.md) for
detailed ownership, sequencing, security boundaries, lifecycle, and migration
scope.

## Public Entry Points

Use canonical package imports for single-page article work:

```python
from tldw_Server_API.app.core.Web_Scraping.content import ContentMetadataHandler
from tldw_Server_API.app.core.Web_Scraping.extraction import extract_article_data_from_html
from tldw_Server_API.app.core.Web_Scraping.orchestration import (
    scrape_article,
    scrape_article_blocking,
    scrape_article_sync,
)
```

- `scrape_article`: async single-page article result.
- `scrape_article_blocking`: synchronous article result for threads without an
  active event loop.
- `scrape_article_sync`: legacy synchronous raw-browser HTML result.
- `extract_article_data_from_html`: extraction when acquisition is already
  complete.
- `ContentMetadataHandler`: shared metadata normalization.

`Article_Extractor_Lib.py` remains a supported compatibility module. Do not add
new internal imports to it when a canonical owner exists.

With `strategy_order=None`, regex matches are non-terminal enrichment. They are
copied onto a later article success or final no-content result but never make
default extraction successful by themselves. An explicit strategy order keeps
ordered first-success behavior, including terminal regex success.

## Routing configuration

Canonical article and enhanced crawl requests share validated rules for up to
16 recent YAML file revisions per process. Each revision keeps up to eight
routers keyed by user-agent mode and the robots default. Each URL gets a fresh
plan, including the current backend override and any rotating user agent.

The router checks path, device, inode, size and nanosecond modification and
change times before reuse. Replace the file atomically when updating rules.
Missing files use default routing and parse errors follow the existing caller
error handling. Neither case serves a previously cached revision.

## HTTP Integration

- `POST /api/v1/research/websearch` runs provider search with optional subquery,
  relevance, and aggregation stages.
- `/api/v1/web-scraping/status`, `/api/v1/web-scraping/job/{job_id}`,
  `/api/v1/web-scraping/service/*`, `/api/v1/web-scraping/progress/*`,
  `/api/v1/web-scraping/cookies/*`, and
  `/api/v1/web-scraping/duplicates/check` manage the enhanced scraper.

The management router uses the `web-scraping` API route key and may be disabled
by route policy. Use `WebScrapingService` for in-process enhanced-scraper
integration; do not import endpoint functions as a service API.

## Architecture

The canonical article path is `orchestration.scrape_article`: immutable plan,
primary target admission, optional Phase 3 preflight, bounded HTTP or guarded
browser acquisition, fresh checks for later destinations, bounded extraction
offload, and the compatibility dictionary result. Enhanced crawl/job behavior
remains separate from this single-page path.

Preflight is advisory and fail-open for extraction. Primary policy admission is
blocking and happens before analyzer or acquisition network work. When preflight
is enabled, a positive `web_scraper_preflight_timeout_s` covers primary policy
admission and all probes together. Expiry before admission prevents acquisition.
After admission, expiry stops analysis and leaves extraction on its configured
route. Cleanup may take additional time to release resources. Explicit route
and configuration choices override analyzer advice. Cancellation propagates.

Async admission offloads the central URL policy check and allows two seconds
including executor queue time. Unresolved targets are denied before robots
handling in both modes. An admitted target retains its checked IPv4 and IPv6
addresses for this operation. Robots admission reuses that decision and
requires matching addresses to reuse a cached document. Transports, redirects
and new targets still require fresh checks.

### Web Search Ownership

`WebSearch_APIs.py` remains the compatibility import path for existing callers.
It re-exports the existing callables from their implementation modules:

- `search/registry.py` re-exports the canonical backend search-engine capability
  catalog, aliases, and per-surface allowlists from
  `core/Utils/search_registry.py` (kept in foundation `core.Utils` so `Utils.py`
  and higher layers share one source without upward dependencies).
- `search/dispatch.py` owns provider selection, result normalization, per-query
  limits, and the existing provider stubs. `perform_websearch` returns normalized
  results; `process_web_search_results` takes provider-shaped input.
- `search/workflow.py` owns subquery and discussion search, relevance and
  selection, and aggregation.
- `search_providers/` owns the provider requests and their matching parsers.
- `search_support.py` owns shared search configuration, outbound policy helpers,
  and log redaction used by the search layers.

Raw search is discovery only. When relevance selects a result for page capture,
the workflow calls `orchestration.scrape_article`. Article orchestration owns
target admission and optional preflight; search does not run the analyzer
separately or expose its metadata in search responses. Failed, denied, or empty
captures keep the existing snippet fallback, while task cancellation propagates.
Result URLs receive their own ordinary policy checks and do not inherit the
server-configured Searx authority described in
[ADR-090](../../../../Docs/ADR/090-configured-searx-egress-policy.md).

## Configuration

Important settings in the `[Web-Scraper]` section of
`tldw_Server_API/Config_Files/config.txt` include:

- `web_scraper_default_backend`: `auto`, `curl`, `httpx`, or `playwright`.
- `web_scraper_retry_count`: direct-browser retry count.
- `web_scraper_retry_timeout`: direct-browser timeout in seconds.
- `web_scraper_stealth_playwright`: enables optional browser stealth behavior.
- `web_scraper_preflight_analyzers`: enables the pre-scrape analyzer.
- `web_scraper_preflight_timeout_s`, `web_scraper_preflight_scan_depth`,
  `web_scraper_preflight_find_all_waf`, and
  `web_scraper_preflight_impersonate`: analyzer controls.
- `web_scraper_preflight_include_results`: attaches successful analyzer output
  as `preflight_analysis`.
- `web_scraper_playwright_no_sandbox`: controls the analyzer browser launch
  option where supported.
- `web_scraper_preflight_enable_external_tools`: controls governed external
  probes. The absent-setting Phase 3 compatibility behavior is retained until
  Phase 7.

The `[Web-Scraping]` section owns the direct article runtime limits and wait:

- `stealth_wait_ms`: delay after browser navigation when stealth is enabled.
- `web_scraper_max_article_bytes`: lightweight response and rendered-HTML
  limit, default 16 MiB.
- `web_scraper_max_browser_transfer_bytes`: aggregate browser transfer limit,
  default 64 MiB.

The single-page limits accept positive integers no greater than 1 GiB. Invalid
values use defaults. They do not alter enhanced scraper or recursive crawl
acquisition in Phase 4.

Web-search settings live in `[Search-Engines]` and are normalized under
`load_and_log_configs()["search_engines"]`. Configure
`search_provider_default`, language and result controls, and the applicable
provider key, engine ID, country, or endpoint. Common keys cover Google, Brave,
Kagi, Tavily, Serper, Exa, Firecrawl, Yandex, and Searx; DuckDuckGo does not
require credentials.

## Security Boundary

Target admission and actual network dispatch are separate decisions. HTTP
redirects and browser HTTP/WebSocket destinations receive fresh egress checks.
The guarded browser installs interception before navigation, blocks service
workers, accounts for transfer bytes, and fails closed when required controls
are unavailable.

Browser route checks validate URLs but do not pin Chromium DNS resolution.
Deployments requiring resolved-IP pinning must use a capable HTTP transport and
disable Playwright selection and fallback.

The direct-browser profile preserves the effective user agent, caller cookie
dictionaries, retries, timeout, stealth behavior, and established viewport.
Navigation first waits for `domcontentloaded`, followed by the configured stealth
delay when stealth is enabled or a `networkidle` wait otherwise.
Plan headers, plan cookies, and proxies remain lightweight-only inputs until a
separate cross-origin credential review approves browser support.

## Results And Failures

Article results retain the legacy dictionary fields such as `url`, `title`,
`author`, `date`, `content`, and `extraction_successful`. Orchestration-owned
faults use `policy_error`, `fetch_error`, `browser_error`,
`response_too_large`, or `extraction_error`. Deliberate policy denials preserve
compatibility strings such as `Blocked by outbound policy` or
`Egress denied: <reason>` plus bounded `policy_*` fields. Ordinary no-content
results may be unsuccessful without any `error` field. Optional successful
preflight output is attached under `preflight_analysis` only when configured.

Metrics use sanitized, bounded stages, backends, outcomes, and failure codes;
they have no hostname or domain labels. Logs may include a bounded sanitized
hostname. Do not add full URLs, query strings, raw errors, cookies, headers, or
unbounded metric labels.

## Compatibility And Deferred Scope

Keep legacy imports for external compatibility and for crawl, sitemap,
bookmark, source-file, ingestion, batching, progress, and queue/job behavior
that has not moved. `scrape_article_async(context, ...)` remains crawl-bound and
is not the canonical single-page facade.

The `crawl` and `jobs` packages own recursive traversal and process-local job
state as described in
[ADR-105](../../../../Docs/ADR/105-web-scraping-crawl-and-process-local-job-ownership.md).
The queue retries failed pages only for the structured `extraction_timeout`
code, up to the job's `max_retries`. Policy denials and duplicate content
always end the attempt sequence. Live callers receive the original failure
while polling history reports a safe category.

The enhanced scraper remains separate until its retry, job, and extraction
semantics have their own migration design. The parallel legacy `WebSearch`
package is unchanged. Phase 7 compatibility-wrapper and proven dead-code removal is
also deferred until inventory-backed migration and deprecation gates are met.

### Recursive crawl links

Enhanced FIFO and best-first crawls retain the first resolved URL for requests and
article provenance. Frontier keys ignore fragments, default HTTP(S) ports, host
case and recognized tracking parameters. They retain query order, repeated keys,
path parameters and slash distinctions. Collection and media deduplication still
use the separate legacy URL normalizer.

The content filter and scorer inspect only the final path segment. A dotted
directory such as `/api/v1.2/` does not give `/api/v1.2/guide` an extension.
A single leading dot is part of the filename. A further suffix such as
`.pdf` still identifies a document.

## Enhanced scraper fingerprints

The enhanced scraper records a normalized SHA-256 digest once per successful
extraction. Its local cache lives at `Databases/webscraper/content_hashes.sqlite3`.
Each admitted user has a separate history. Revisiting the original URL updates
the title and last-seen time. A different URL with the same content is a
duplicate and updates only the last-seen time. Both preserve first-seen time.
The check and write share one SQLite transaction across local workers.

Each owner retains the newest 1,000 distinct digests in insertion order by
default, matching the default page-attempt and completed job counts. Repeat
visits do not consume slots or reorder history. Embedded callers may set a
positive `max_entries` on `ContentDeduplicator`. Workers sharing a cache should
use the same setting. A lower limit takes effect on each owner's next cache
access, before duplicate checks. Raising the limit cannot recover evicted
entries. Evicted content can be accepted again. This cache is
independent of durable Media DB duplicate checks. Watchlist sitemap discovery
requests only URLs and has no article owner, so each run checks duplicates in
a separate temporary cache that is removed after its workers drain.

At first use, valid `content_hashes.json` entries are imported in file order up
to the retention limit, keeping the newest entries. Legacy history has no
verified owner and is visible only to unscoped local calls. The source file is
left intact and the migration marker commits with the import, so a restart
cannot restore evicted entries. If only a legacy pickle exists, use the
[opt-in migration procedure](../../../../Docs/Operations/Security_Remediation_Runbook_2026_02_10.md).
Stop old workers before switching formats because they still write JSON.

## Extension Points

For a web-search provider, add its `[Search-Engines]` loader entries when needed,
implement `search_web_<provider>` and `parse_<provider>_results` in
`search_providers/`, register the engine in `core/Utils/search_registry.py`
(re-exported via `search/registry.py`), and update `search/dispatch.py`.
Immediately before every provider request, call
`_enforce_provider_outbound_policy(url, source="websearch_<provider>")`; provider
APIs use the shared raw-egress decision with `respect_robots=False`. Add focused
provider, parser, endpoint, policy-denial, and sanitization tests.

For crawl-specific behavior, extend `EnhancedWebScraper`, expose the operation
through `WebScrapingService`, and add a management route only when remote control
is required. Preserve service lifecycle, queue, retry, progress, and
deduplication ownership; canonical single-page changes belong in
`orchestration`.

## Development

Regenerate the compatibility inventory after import changes:

```bash
python Helper_Scripts/web_scraping_refactor_inventory.py \
  --root . \
  --json Docs/Design/web_scraping_refactor_import_inventory.json \
  --markdown Docs/Design/WebScraping_Refactor_Import_Inventory.md
python -m pytest -q \
  tldw_Server_API/tests/WebScraping/test_refactor_import_inventory.py
```

Run both `tldw_Server_API/tests/Web_Scraping` and
`tldw_Server_API/tests/WebScraping` before changing compatibility behavior.
Focused suites include:

- `tldw_Server_API/tests/Web_Scraping/test_phase4_extraction_pipeline.py`;
- `tldw_Server_API/tests/Web_Scraping/test_phase4_article_orchestration.py`;
- `tldw_Server_API/tests/Web_Scraping/test_phase4_article_compatibility.py`;
- `tldw_Server_API/tests/Web_Scraping/test_phase3_preflight_*.py`;
- `tldw_Server_API/tests/Web_Scraping/test_enhanced_web_scraping_guards.py`;
- `tldw_Server_API/tests/WebSearch/integration/test_websearch_endpoint.py`;
- `tldw_Server_API/tests/WebSearch/integration/test_websearch_engines_endpoint.py`;
- `tldw_Server_API/tests/WebScraping/test_refactor_import_inventory.py`.
