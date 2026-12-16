# Web Scraping Architecture

## Overview

`Web_Scraping` provides three related but separate capabilities:

- governed single-page article acquisition and extraction;
- enhanced crawl and job-queue scraping;
- multi-provider web search and result aggregation.

Phase 4 made the single-page path canonical without removing the Phase 3
pre-scrape analyzer or the legacy compatibility surface. Phase 5 composes crawl
and process-local job ownership around that same page route. Phase 6 split the
live web search providers, dispatch, and workflows into dedicated modules while
preserving `WebSearch_APIs.py` as a compatibility facade.

## Package Ownership

| Package or module | Responsibility |
| --- | --- |
| `content` | HTML-to-Markdown conversion and content metadata normalization. |
| `selectors` | Canonical selector models, catalog loading, and selector resolution. |
| `safe_regex.py` | Bounded regular-expression execution and stable regex failures. |
| `extraction` | Extraction strategies, strategy ordering, caches, traces, and normalized results. |
| `orchestration` | Article plans, policy/preflight, acquisition, extraction offload, and composition of crawl and job capabilities through the canonical `article.start_page` route. |
| `runtime` | Shared request, timeout, fetch, browser, and policy protocols used by orchestration. |
| `preflight` | Governed advisory analyzers, scoring, recommendations, and advice precedence. |
| `crawl` | Immutable profiles/limits, bounded discovery/frontier, traversal, and versioned continuation; injected acquisition/policy ports, never service or wrapper imports. |
| `jobs` | Bounded process-local admission, retries, cancellation, physical drain and safe polling/history; injected page executor, never orchestration or service imports. |
| `enhanced_web_scraping.py` | Public compatibility adapters, cookie/session capabilities, deduplication and instance/service composition. |
| [`search_providers/`](../../tldw_Server_API/app/core/Web_Scraping/search_providers/) | Ten provider modules, each owning its requests and matching result parsers. |
| [`search/dispatch.py`](../../tldw_Server_API/app/core/Web_Scraping/search/dispatch.py) | Provider selection, result normalization, per-query limits, and existing provider stubs. |
| [`search/workflow.py`](../../tldw_Server_API/app/core/Web_Scraping/search/workflow.py) | Subquery and discussion search, optional callback-based review, relevance and selection, and aggregation. |
| [`search_support.py`](../../tldw_Server_API/app/core/Web_Scraping/search_support.py) | Shared lazy configuration cache, outbound-policy helpers, and log redaction. |
| [`WebSearch_APIs.py`](../../tldw_Server_API/app/core/Web_Scraping/WebSearch_APIs.py) | Compatibility re-exports for existing callers. |
| `Article_Extractor_Lib.py` | Compatibility exports and legacy crawl/sitemap/URL-level adapters; bookmark, source-file and ingestion conveniences remain supported. |

Internal consumers should import moved single-page responsibilities from
`content`, `extraction`, or `orchestration`. Legacy imports remain supported for
external callers, compatibility tests, and responsibilities that have not yet
moved.

## Integration Surfaces

Application code should use the canonical Python facades documented in
the [package README](../../tldw_Server_API/app/core/Web_Scraping/README.md). The
HTTP integration points are:

- `POST /api/v1/research/websearch` for provider search, optional subqueries,
  relevance analysis, and aggregation;
- `/api/v1/web-scraping/status`, `/api/v1/web-scraping/job/{job_id}`,
  `/api/v1/web-scraping/service/*`, `/api/v1/web-scraping/progress/*`,
  `/api/v1/web-scraping/cookies/*`, and
  `/api/v1/web-scraping/duplicates/check` for enhanced-scraper management.

The management router is registered under the `web-scraping` API route key and
can be disabled through the normal route policy. Callers must handle a disabled
route as an unavailable capability rather than importing endpoint internals.

## Approved Phase 4 Behavior Changes

Phase 4 permits only the following runtime behavior changes from the approved
design:

1. With `strategy_order=None`, regex is bounded, non-terminal enrichment. Regex
   matches may enrich a later success or the final failure, but cannot make
   default article extraction successful by themselves. Any explicit strategy
   order preserves ordered first-success behavior, including terminal regex
   extraction.
2. Caller cancellation is re-raised instead of becoming fallback, retry, or a
   failure dictionary.
3. Moved synchronous scrape entry points reject active-event-loop calls before
   policy, configuration, metrics, browser, or network side effects.
4. Invalid, oversized, or timed-out generated and configured regexes return
   stable sanitized failures under bounded execution.
5. The individual-URL service caller uses the supported `system_message`
   keyword instead of `system_prompt`.
6. The legacy raw-browser synchronous path performs governed admission before
   network access while preserving its distinct result shape.
7. Public boundaries replace raw provider, regex, selector, and transport
   exception text with deterministic sanitized failure codes.
8. Extraction submission uses bounded admission, the existing worker setting,
   a 64-worker ceiling, and a conservative default rather than an unbounded
   executor queue.
9. Direct async Playwright acquisition installs target, redirect, subresource,
   service-worker, and WebSocket egress controls before navigation.
10. Moved observability removes full URLs, query strings, `url`, `base_url`, and
    raw-error fields while retaining existing metric names and non-sensitive,
    low-cardinality labels.
11. Direct article acquisition bounds HTTP response bodies, browser transfer
    totals, and rendered HTML and reports `response_too_large` when a limit is
    exceeded.

The `content` and `selectors` packages are compatibility-preserving ownership
moves, not additional semantic changes; existing content envelopes, selector
DSL behavior, caches, and compatibility exports remain intact except for the
approved bounded-regex failures in selector transforms. Single-page article
paths are canonical through `orchestration.scrape_article`,
`scrape_article_blocking`, and `scrape_article_sync`. Collections, Evaluations,
RAG, Watchlists, Workflows, WebSearch, and web-scraping services use canonical
facades where the moved responsibility is available; mixed and deferred
consumers retain safe legacy imports. Legacy imports remain supported.
The Phase 3 preflight remains integrated, optional, advisory, and fail-open for
extraction after successful primary admission; explicit caller choices still
take precedence. All behavior outside this allowlist remains compatible.

## Configuration

- `web_scraper_retry_count` - integer retry attempts.
- `web_scraper_retry_timeout` - seconds per navigation; converted to milliseconds for Playwright.
- `web_scraper_stealth_playwright` - boolean; string values like "true", "1", "yes" are accepted.
- `web_browser_transport_mode` - browser escalation admission mode: `auto`, `disabled`, `url_guarded`, or `attested_proxy`. Set it with `WEB_BROWSER_TRANSPORT_MODE` or under `[Web-Scraper]`; the legacy `[Web-Scraping]` section remains readable. The environment variable takes precedence.

## Single-Page Article Flow

`orchestration.scrape_article` is the canonical async entry point:

1. Load configuration and snapshot an immutable `ArticlePlan`.
2. Evaluate the target through the shared outbound-policy boundary.
3. Stop before analyzer or acquisition work when target admission is denied or
   fails.
4. If enabled, run the Phase 3 pre-scrape analyzer in one governed execution
   context.
5. Apply successful analyzer advice only to automatic choices. Explicit route
   or configuration choices take precedence.
6. Attempt bounded lightweight acquisition unless Playwright was selected.
7. Re-evaluate egress for redirects and each later network destination; target
   admission and preflight advice are not reusable network authorization.
8. Use guarded browser fallback only when routing and compatibility rules allow
   it.
9. Enforce browser-transfer and rendered-HTML limits before extraction.
10. Offload synchronous extraction through the bounded extraction executor.
11. Attach successful public preflight metadata only when configured and return
    the legacy dictionary result shape.

Optional preflight failures and timeouts are fail-open for extraction and retain
the configured route. Caller cancellation always propagates. The analyzer
results remain attached under `preflight_analysis` only when
`web_scraper_preflight_include_results` is enabled and the overall preflight
result is successful.

Phase 3 also preserves the legacy external-tool default until Phase 7. When
`web_scraper_preflight_enable_external_tools` is absent, an installed
`wafw00f` remains enabled and its first use emits one process-level
compatibility warning and metric. Explicit true or false values are
authoritative; malformed explicit values disable the tool and emit a sanitized
warning.

`scrape_article_blocking` provides the synchronous article result. The legacy
`scrape_article_sync` entry point preserves its raw-browser HTML result shape.
Both reject calls from a thread with an active event loop before configuration,
metrics, browser startup, or network side effects.

## Acquisition Security

Primary target admission uses `preflight.evaluate_target`; actual HTTP and
browser dispatches use fresh egress decisions. HTTP redirects retain the shared
HTTP client's resolution and credential-stripping controls. The guarded article
browser installs HTTP and WebSocket interception before navigation, blocks
service workers, checks each destination, and fails closed when required
interception or transfer accounting is unavailable.

### Browser Transport Admission

The durable admission and attestation decision is recorded in
[ADR-042](../ADR/042-browser-transport-admission-and-attestation.md); it composes
with the central outbound egress policy in ADR-026 without changing that ADR's
scope.

URL-policy checks resolve and validate a destination before dispatch, and
Playwright routes re-check navigation redirects, frames, subresources, HTTP
requests, and WebSockets. Those checks remain necessary, but they do not pin
Chromium's DNS result or verify the connected peer. Browser escalation therefore
uses this additional admission decision:

| Configured mode | Runtime profile | Attestation | Result |
| --- | --- | --- | --- |
| `disabled` | Any | Any | Denied with `browser_transport_disabled`. |
| Malformed | Any | Any | Denied with sanitized mode `disabled` and `browser_transport_config_invalid`. |
| `auto` or `url_guarded` | Exact `single_user` auth and `compat` outbound policy | Ignored | Allowed as legacy URL-guarded transport; `dns_peer_attested=false`. |
| `auto` or `url_guarded` | Any other auth/policy combination | Any | Denied with `browser_transport_unattested`. |
| `attested_proxy` | Any | Missing or incomplete | Denied with `browser_transport_unattested`. |
| `attested_proxy` | Any | Governed proxy routes every request, pins DNS, and verifies the peer | Allowed with `dns_peer_attested=true`. |

Setting `attested_proxy` alone never grants access. TASK-13139.2 supplies no
production attestor or proxy, so default runtime callers cannot claim that
mode's evidence. Provider errors, wrong provider types, malformed auth values,
and malformed policy values fail closed.

Credentialless governed HTTP extraction remains available when browser
escalation is denied. A request returns the browser denial only if the
lightweight path cannot satisfy it and browser acquisition is attempted. Direct
article retrieval uses this bounded shape:

```json
{
  "url": "https://article.example/start",
  "title": "N/A",
  "author": "N/A",
  "date": "N/A",
  "content": "",
  "extraction_successful": false,
  "error": "browser_transport_unavailable",
  "capability": {
    "name": "safe_browser_transport",
    "available": false,
    "configured_mode": "auto",
    "effective_mode": "disabled",
    "dns_peer_attested": false,
    "reason": "browser_transport_unattested"
  }
}
```

Preflight analyzers expose only the fixed codes `browser_transport_disabled`,
`browser_transport_unattested`, or `browser_transport_config_invalid`, each with
the message `Safe browser transport is unavailable.` No raw URL, address,
header, cookie, credential, proxy URI, configuration value, or exception text is
included.

Wave 0 does not add authenticated browser sessions, persistent browser cookies,
a proxy, or a resolver. Request-scoped cookies do not make an unattested browser
transport safe. Any authenticated browser capability remains dependent on
TASK-13100.

Browser route validation is URL-level enforcement. It does not pin Chromium's
DNS resolution to an address approved earlier, so it must not be described as
resolved-IP pinning. Deployments that require transport-level pinning should use
a pin-capable HTTP transport and disable Playwright selection and fallback.

The direct Playwright compatibility profile intentionally supports the effective
user agent, caller-provided Playwright cookie dictionaries, retry and timeout
settings, optional stealth behavior, and the established headless viewport.
Navigation first waits for `domcontentloaded`, followed by the configured stealth
delay when stealth is enabled or a `networkidle` wait otherwise.
Plan cookies, extra headers, and proxies remain lightweight-path inputs in Phase
4. Enabling them for browser contexts requires a separate credential and
cross-origin security review.

## Limits And Failures

Each article request snapshots two byte limits:

- `web_scraper_max_article_bytes`: 16,777,216 bytes by default for lightweight
  response bodies and rendered HTML passed to extraction.
- `web_scraper_max_browser_transfer_bytes`: 67,108,864 bytes by default for
  aggregate encoded browser HTTP and WebSocket transfer.

Only positive integer values up to 1 GiB are accepted; invalid values use the
defaults. These Phase 4 limits apply to the canonical async, blocking, and raw
browser single-page entry points. They do not change enhanced-scraper or
crawl-bound acquisition.

Faults owned by article orchestration use stable `error` codes:
`policy_error`, `fetch_error`, `browser_error`, `response_too_large`, and
`extraction_error`. Regex, selector, and provider components have their own
stable scoped codes, including `regex_invalid`, `regex_too_large`,
`regex_timeout`, `selector_invalid`, and `provider_error`; those codes are not a
promise that every unsuccessful article dictionary has an `error` field.

Deliberate policy denials retain compatibility payloads. Robots denials use
`error="Blocked by outbound policy"`; other egress denials use
`error="Egress denied: <reason>"` and include bounded `policy_*` fields. The
blocking compatibility path may use `error="Outbound policy evaluation failed"`
for a policy-check failure. An ordinary no-content result instead reports
`extraction_successful=False` and may have no `error` field at all.

Logs and metrics sanitize URLs and errors to avoid credentials, query strings,
raw failures, and high-cardinality labels. Metrics use bounded stage, backend,
outcome, and failure-code labels without hostnames; logs may include only a
bounded sanitized hostname.

## Executor Lifecycle

Synchronous extraction runs in generation-owned bounded executors. Reload and
shutdown never forcibly cancel admitted synchronous futures. Reload closes
admission to the old generation, drains its admitted work with
`cancel_futures=False`, opens a replacement generation, and resumes waiters
against that replacement. Shutdown rejects waiting and new submissions, enters
the terminal shut-down state, and drains admitted work with
`cancel_futures=False` without opening a replacement. Forked children reset
inherited executor state before accepting work. Lifecycle helpers live in
`orchestration.executor`; application shutdown and tests must use those helpers
rather than closing executor internals directly.

## Enhanced Crawling And Web Search

The enhanced scraper retains rate limiting, prioritized jobs, cookie/session
management, content deduplication, and best-first crawl scoring. `orchestration.crawl`
composes `crawl.engine.run_crawl` with the canonical page attempt. Direct and queued
attempts use the same admission, preflight analysis/advice, acquisition, extraction,
discovery and result conversion. Discovery retains the acquired document's request,
final and parent URLs without a second unauthenticated fetch.

### Stored scraping cookies

Both methods on `/api/v1/web-scraping/cookies/{domain}` require a platform
administrator. POST replaces the exact registration in that administrator's
profile. An empty list clears it. GET returns cookie names and a count for the
exact registration, including any explicit port. Values are omitted.

- In `single_user` mode, the scraper keeps using `Databases/webscraper/cookies.json`.
- In `multi_user` mode, it selects `cookies.<sha256-of-owner-id>.json` in that
  directory using the authenticated owner's ID. Anonymous jobs receive no stored
  cookies. Hashing the filename does not encrypt its contents.
- On upgrade, multi-user deployments ignore the old shared file. Review the
  existing registrations locally. Each administrator should re-register only
  the cookies they own using POST under their own identity. Retire the old file
  according to local retention policy before switching back to single-user mode,
  which would otherwise reuse it. Restrict filesystem access to all jar files.

Simple stored name/value pairs apply to the registered host and explicit port.
An explicit cookie domain may include subdomains of that registration unless
`hostOnly` is true. Both backends check the path boundary, HTTPS requirement
and expiry (Unix seconds, with `-1` for a session cookie). Name conflicts favor
the more specific applicable domain, then the longest matching path within a
registration. Explicit caller cookies override stored values and routing rules
take final precedence. Simple caller cookies apply to each supplied batch URL
and stay on the seed origin during discovery. See [ADR-341](../ADR/341-scraping-cookie-ownership.md).

### Phase 5 Ownership And Limits

The seven profiles remain distinct: `legacy_recursive`, `enhanced_recursive`,
`legacy_sitemap`, `enhanced_sitemap`, `legacy_url_level`, `enhanced_url_level`, and
`enhanced_batch`. The legacy synchronous recursive entry preserves its sync
envelope. Page-cap meanings, ordering, filters/scoring, cookies, analyzer advice,
public extraction fields and non-secret nested extra fields remain profile-specific.

Trusted composition-time `CrawlLimits` defaults are 1,000 page attempts, 20,000
network requests, 1,000 browser attempts, 2,000 active probes, 1,073,741,824 transfer
bytes, 50,000 discovered candidates, 65,536 bytes per URL, 67,108,864 total discovered
URL bytes, 10,000 frontier entries, and 1,800 execution seconds. They are finite,
validated safety allowances, not new public request settings. Redirects, retries,
robots, discovery, subresources and probes consume their actual allowances once;
byte limits apply while receiving data. Policy-denied requests never dispatch.
The actual lazy batch producer bounds and charges each consumed URL before job
creation, not on queue-pressure retries. Controlled acquisition checks initial,
redirect (raw and resolved) and final URLs even when discovery is disabled.

`QueueLimits` defaults are 128 pending and 256 live jobs, 262,144 bytes per private
normalized payload, 16,777,216 aggregate payload bytes, and 67,108,864 history bytes.
`max_concurrent` remains separate; default completed retention is 1,000 records.
Admission is immediate and atomic across priorities. Overload, oversized payload
and stopping reject before acceptance. Retry uses the original reservation;
bounded batch producers do not create an unbounded external waiter population.

Logical completion/cancellation is not physical drain. A live extraction thread
keeps its executor permit, queue reservation and checkpoint exclusion until actual
return, and its late result cannot install into a stopped crawl. Service startup
and entered shutdown are serialized and owned independently of cancelled waiters.
Native browser guards remain installed until the owned browser actually exits.
Browser-scope Fetch interception uses the existing public Playwright connection;
it does not require startup hooks, private library patches or a second connection.
Preflight adapts browser-scope Fetch into its existing route/control ports before
creating contexts; context routing retains resource blocks but does not duplicate
dispatch admission. Its finite callbacks and native commands remain owned until
actual browser retirement and command drain. Controlled direct article browsers
reuse existing Fetch admission while retaining direct cookies and serialization.

### Outcomes And Recovery

The canonical `CrawlReport` distinguishes completed, partial, failed and cancelled
outcomes. Normal completion reasons are `frontier_exhausted` and `page_cap_reached`.
Services consume the report before summary/storage and carry `crawl_outcome` through
responses, progress, ephemeral results and persistent/ingestion receipts. Storage
disposition is separate. A later postprocessing cancellation cannot rewrite an
already published crawl outcome or roll back committed ingestion.

Direct list APIs preserve normal lists and established structured failure lists.
An otherwise ambiguous interruption raises `CrawlInterrupted` with its report and
partial articles; cancellation remains the original `CancelledError`, carrying
its finalized report through adapters and service progress. Watchlists sitemap
discovery propagates those parent stops without fallback/refetch; ordinary
recoverable errors keep the existing `[base_url]` fallback. It is not appropriate
to add `CrawlInterrupted` to the noncritical catch tuple.

Versioned checkpoints bind owner/crawl/profile/options and spent budgets, re-admit
restored work under current policy, and retain unfinished work on interruption.
Secure service roots validate bounded input, path/descriptor capabilities and
single-writer exclusion, including same-process and inherited descriptors. Legacy
trusted-local checkpoints remain supported; unsupported secure-root capabilities
fail closed. Native Windows trusted-local behavior has not been certified here.
Legacy recursive periodic saves retain the literal modulo-ten successful-page
counter condition after atomic disposition, including zero and failed pages at a
multiple of ten (except the transport-unavailable break). Active saves use the
execution deadline and existing owned file operations. Their `stop_reason=None`
snapshots retain known counters/duration but conservatively mark resume history
incomplete, without invalidating live accounting. Finalization waits behind any
still-running file operation before another save/close and retains writer exclusion
through actual page/file drain. These remain best-effort, not crash-proof recovery.
Quiesce admission and drain owned work before rollback; an older binary is not
assumed to read Phase 5 checkpoints, and deleting data is not recovery.

### Web Search Architecture

The ten modules in `search_providers/` cover Brave, DuckDuckGo, Exa, Firecrawl,
4chan, Google, Kagi, Searx, Serper, and Tavily. `search/dispatch.py` calls those
adapters and parsers: `perform_websearch` returns normalized results, while
`process_web_search_results` takes provider-shaped input. `search/workflow.py`
uses dispatch to compose search and analysis; existing caller imports through
`WebSearch_APIs.py` remain supported.

Provider requests use the shared raw-egress precheck without robots checks for
provider APIs, and the actual requests use checked transport. For both JSON and
HTML, Searx passes the same exact-origin scope from current server configuration
to the precheck and transport when the origin matches. Result URLs do not
inherit that scope. See [ADR-090](../ADR/090-configured-searx-egress-policy.md).

Raw search only discovers results. When relevance selects a result for capture,
the workflow calls `orchestration.scrape_article` with the result URL. Article
orchestration owns admission and optional preflight; search neither invokes the
analyzer separately nor exposes its metadata. Failed, denied, or empty captures
keep the existing snippet fallback, and task cancellation propagates.

### Web Search Provider Configuration

Provider settings live in the `[Search-Engines]` section of
`tldw_Server_API/Config_Files/config.txt` and are normalized under
`load_and_log_configs()["search_engines"]`. Shared settings include
`search_provider_default`, query/result languages, result limits, subquery and
rerank controls, and relevance/final-answer LLM choices. Provider settings
include Google API key and engine ID, Brave keys and country, Kagi, Tavily,
Serper, Exa, Firecrawl, and Yandex credentials, plus the Searx endpoint. A
provider that does not require credentials, such as DuckDuckGo, still uses the
same dispatch and outbound-policy boundary.

To add or extend a provider:

1. Add its `[Search-Engines]` settings and normalized loader entries when the
   provider needs configuration.
2. Implement `search_web_<provider>` and `parse_<provider>_results` in
   `search_providers/`, keeping provider response handling there and preserving
   the existing normalized result shape at dispatch.
3. Immediately before every provider network request, call
   `_enforce_provider_outbound_policy(url, source="websearch_<provider>")`.
   Use the helper from `search_support.py`, which delegates with
   `respect_robots=False` for provider APIs, and send the actual request through
   the existing checked transport.
4. Update `perform_websearch` and `process_web_search_results` in
   `search/dispatch.py`, and `SUPPORTED_WEBSEARCH_ENGINES` in
   [`websearch_schemas.py`](../../tldw_Server_API/app/api/v1/schemas/websearch_schemas.py).
5. Add provider, parser, endpoint-routing, policy-denial, and sanitization tests.

### Enhanced Scraper Extension Point

Extend the existing `crawl`/`jobs` owners through their injected protocols, and
compose capabilities in `orchestration` or the compatibility/service adapter.
Expose service operations through `WebScrapingService` when remote control is
required. Never import orchestration, services or wrappers into `crawl`/`jobs`,
introduce a second page implementation, or bypass canonical target admission.

## Compatibility And Follow-On Work

`Article_Extractor_Lib.py` remains importable and re-exports canonical Phase 4
APIs. Its crawl/sitemap/URL-level adapters now compose the canonical crawl owner;
bookmark, source-file and ingestion conveniences remain supported. Do not remove
these exports or migrate mixed consumers solely to reduce inventory counts.

Phase 5 does not migrate to central Jobs or claim recursive throughput parity;
direct recursive traversal remains sequential. The Phase 6 split applies only
to live search in `Web_Scraping`; migration of the parallel legacy `WebSearch`
package remains deferred. Phase 7 compatibility-wrapper and proven dead-code
removal remains deferred until the inventory-backed migration and deprecation
gates are satisfied.

## Inventory And Verification

Regenerate compatibility inventory whenever imports change:

```bash
python Helper_Scripts/web_scraping_refactor_inventory.py \
  --root . \
  --json Docs/Design/web_scraping_refactor_import_inventory.json \
  --markdown Docs/Design/WebScraping_Refactor_Import_Inventory.md
python -m pytest -q \
  tldw_Server_API/tests/WebScraping/test_refactor_import_inventory.py
```

Focused coverage is organized as follows:

- extraction contracts and ordering:
  `tldw_Server_API/tests/Web_Scraping/test_phase4_extraction_*.py`;
- article planning, orchestration, browser, compatibility, and executor:
  `tldw_Server_API/tests/Web_Scraping/test_phase4_article_*.py` and
  `tldw_Server_API/tests/Web_Scraping/test_phase4_extraction_executor.py`;
- Phase 3 preflight compatibility and governed analyzers:
  `tldw_Server_API/tests/Web_Scraping/test_phase3_*.py` and
  `tldw_Server_API/tests/WebScraping/integration/test_phase3_preflight_browser_smoke.py`;
- enhanced scraping and management endpoints:
  `tldw_Server_API/tests/Web_Scraping/test_enhanced_web_scraping_guards.py` and
  `tldw_Server_API/tests/WebScraping/integration/test_web_scraping_endpoints.py`;
- provider and endpoint behavior: `tldw_Server_API/tests/WebSearch/` and
  `tldw_Server_API/tests/Web_Scraping/test_websearch_*.py`;
- import compatibility:
  `tldw_Server_API/tests/WebScraping/test_refactor_import_inventory.py`.
- Phase 5 architecture, forbidden-import/cycle negative fixtures, consumer stop
  contracts and package discovery: `test_phase5_architecture.py`,
  `test_phase4_consumer_imports.py`, `test_phase5_crawl_packaging.py` under
  `tldw_Server_API/tests/Web_Scraping`, plus the import inventory suite above;
- combined native crawl/queue/executor/checkpoint/service lifecycle:
  `tldw_Server_API/tests/WebScraping/integration/test_phase5_crawl_lifecycle.py`
  and `test_phase5_enhanced_browser_native.py` in that directory. Run alongside
  the Phase 3 preflight and Phase 4 article smokes with Chromium; skips are not
  native certification. True selector/regex/checkpoint fork assertions execute
  directly in bounded fresh single-thread subprocesses with native-fork warnings
  promoted to errors; executor fork-state unit checks remain distinct.

Broad regression coverage lives under `tldw_Server_API/tests/Web_Scraping` and
`tldw_Server_API/tests/WebScraping`. Cross-consumer certification includes
Collections, Evaluations, RAG, Watchlists, Workflows, WebSearch, and scraping
services.

## References

- `Docs/Design/WebScraping_Refactor_Import_Inventory.md`
- [Accepted Phase 5 ownership ADR](../ADR/105-web-scraping-crawl-and-process-local-job-ownership.md)
- [Phase 5 design](../superpowers/specs/2026-10-04-web-scraping-phase-5-crawl-process-local-jobs-design.md)
- [Phase 5 execution plan](../superpowers/plans/2026-11-01-web-scraping-phase-5-crawl-process-local-jobs.md)
- `Docs/superpowers/specs/2026-07-26-web-scraping-phase-4-extraction-article-orchestration-design.md`
- `Docs/superpowers/plans/2026-07-27-web-scraping-phase-4-extraction-article-orchestration.md`
- `Docs/Product/Completed/WebCrawl_Priority_BFS.md`
- `Docs/Evals/WebScraping_Article_Benchmark.md`
