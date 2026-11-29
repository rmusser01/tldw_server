# Web Scraping Phase 6: Search Provider Split

- **Status:** Draft for requester approval
- **Backlog:** TASK-15702
- **Baseline:** `dev` at `0cb8fe10f7`; refresh the inventory on the implementation base.

## Intent

Make the live WebSearch providers easier to maintain and verify independently
without changing what callers can do. The requester chose a staged split:
extract live provider adapters and parsers first, then move the existing
workflow. Keep the parallel `core/WebSearch` package unchanged in this phase.
Its eventual migration is separate and must account for its different behavior.
The pre-scrape analyzer and canonical article scraper are not modified.

The production entry point is
[`Web_Scraping.WebSearch_APIs`](../../../tldw_Server_API/app/core/Web_Scraping/WebSearch_APIs.py),
used by the Research endpoint, RAG, MCP, Research providers, and Workflows.
It combines provider dispatch, wire requests, provider-specific parsers, result
assembly, and the optional LLM workflow. The
[legacy package](../../../tldw_Server_API/app/core/WebSearch/README.md)
is not a substitute for the live implementation: for example, its Searx and
Serper paths do not implement the live provider contracts.

## Approaches

| Approach | Tradeoff |
| --- | --- |
| Staged provider-first, then workflow (selected) | Certify provider behavior at a stable caller boundary before moving workflow code. Adds a temporary intermediate state but reaches the planned layout in independently verifiable steps. |
| Provider-only extraction | Changes fewer call paths now, but leaves the current workflow in the compatibility module and requires a later move to reach the target layout. |

## Ownership

- `Web_Scraping.search_providers` owns provider-specific options, request
  construction, use of the existing checked HTTP clients, and provider result
  parsing. Move the request and parser for a provider together. Use the existing
  config, HTTP, header, and policy helpers. A shared leaf is justified only by a
  dependency that actually needs to be shared. Preserve config load timing and
  cache behavior, including Searx's fresh server-owned policy input.
- `Web_Scraping.search` owns dispatch, normalized result assembly, and workflow
  behavior: subqueries, discussion filters, relevance, optional review, and
  aggregation. Keep dispatch explicit and reuse the existing result projection.
  Keep the provider wire shapes and parsing details out of the workflow.
- `Web_Scraping.WebSearch_APIs` remains a compatibility entry point. Preserve
  existing imports, call signatures and defaults, sync/async behavior, and
  return and error contracts. Inventory direct and dynamic callers, including
  direct adapter/parser imports and dispatch helpers. Keep scoped re-exports or
  ordinary forwarding functions as appropriate. Neither new package imports
  back through the compatibility module; providers do not import the workflow
  or canonical article scraper. No callers are required to migrate imports
  in Phase 6.

Do not add a plugin registry, framework, transport, browser integration hook,
or dependency. Do not change provider availability or defaults, API or config
schemas, analyzer code, crawl/jobs ownership, or legacy behavior. Do not remove
compatibility imports or dormant provider names; broad cleanup remains Phase 7.

## Behavior To Preserve

| Area | Compatibility requirement |
| --- | --- |
| Engines and provider options | Keep live Google, DuckDuckGo, Brave, Kagi, Searx, Serper, Tavily, Exa, Firecrawl, and 4chan behavior, and the `searxng` alias. Preserve the existing outcomes for accepted-but-unimplemented engines and validation for unknown names. Keep request options, config and credential selection, default values, result limits, request/response formats, and provider-specific fallbacks. |
| Search and results | Preserve direct `perform_websearch` and `process_web_search_results` behavior, including parser mutation where applicable. Keep raw and aggregate endpoint schemas, normalized keys, result ordering, per-query budgets and combined counts, placeholder errors, warnings on partial success, and empty and malformed-response handling. |
| Workflow and callers | Preserve subquery generation, discussion search filtering and result shape, configured LLM selection and usage accounting, relevance and summary fallback, review/selection, and citation output. Preserve auth and request context, thread offload for synchronous work, existing timeouts, and the distinct stop behaviors below. |
| Outbound policy and secrecy | Preserve each existing provider's checked transport, guard, request bounds, scope, and redaction. Keep ADR-090's exact server-configured Searx authority in both JSON and HTML modes. Result-page capture gets its own ordinary policy decision; provider authority does not follow a result URL. Do not conflate the provider API policy with the article robots or preflight decision. |

### Pre-scrape Analyzer

Raw provider search remains discovery only. When existing relevance logic
selects a result for page capture, the workflow still awaits the canonical
[`orchestration.scrape_article`](../../../tldw_Server_API/app/core/Web_Scraping/orchestration/article.py)
with the same arguments, request context and timeout. Do not replace that
call with a direct HTTP fetch or call the analyzer separately. The article
scraper continues to own target admission, optional preflight, advice
precedence, and the existing opt-in `preflight_analysis` scrape-result
field. This does not add analyzer metadata to WebSearch responses.

Preserve the difference between a failed, denied, or empty capture, which
uses the existing snippet/title/URL fallback, and actual task cancellation,
which propagates. Client disconnect currently signals a cooperative stop
that relevance checks between results. It does not interrupt an article
capture or preflight already in flight. Preserve both behaviors and the
existing downstream handling of results collected before the stop.
The analyzer's own fail-open behavior does not change target admission or
any existing explicit backend/method selection.

## Staged Delivery And Evidence

1. **Characterize the current implementation before moving it.** Inventory
   the routes, facade exports and signatures, dispatch and parser branches,
   supported engines and stubs, live consumers, and tests. Reuse the existing
   offline fixtures; add cases for missing contract coverage before refactoring.
   Use representative wire responses and mock at the existing transport/LLM
   boundaries so dispatch, normalization, and response shaping actually run.
2. **Move provider pairs under the current workflow.** Start with Kagi to
   verify the basic request-plus-parser boundary without introducing a second
   transport. Move remaining providers in reviewable groups, checking
   provider-specific modes and fallbacks (including Searx, DuckDuckGo and 4chan)
   before going on. Keep the current entry points operational at each step.
3. **Move the workflow only after provider parity holds.** Move the existing
   workflow and result assembly to `search`; do not rewrite them. Verify
   the compatibility exports and the Research, RAG, MCP and Workflows
   consumer paths. Update the existing Web Scraping import inventory and
   architecture checks to reflect the move. Document the live ownership
   without changing the parallel legacy package.

Run the relevant offline provider request/parse, schema, result-budget,
egress/redaction, and consumer tests at each affected stage. Keep coverage of
missing credentials, malformed responses and pre-existing provider failures.
Keep test assertions when a mock target moves; use the actual owning module
or existing collaborators instead of adding production hooks for tests. Use
deterministic fixture values for response parity, not real timing or live
provider responses. Verify the import path in a clean process and reject new
back-edge imports or duplicate provider state.

The workflow gate must exercise selected-result capture through the real
article orchestration, mocking external I/O, not the scraper or analyzer
handoff. Prove preflight is still reached when enabled, raw search does not
trigger it, and snippet fallback is preserved. Test cooperative disconnect
separately from task cancellation; an endpoint test that only observes the
event being delivered does not establish that relevance honors it. Keep the
existing article preflight coverage for disabled/enabled options, admission
ordering, explicit choice versus advice, and optional payload projection.
Run the existing egress/Searx and affected Phase 3/4/5 regression checks and
repo lint, inventory and scoped security gates before certifying the split.

The builder can choose the remaining provider batch order, internal file count,
and review/PR boundaries. Each checkpoint must leave old imports functional and
be reversible without a data migration or feature flag. Any observed behavior
change requires separate discussion; do not silently fix it or weaken a parity
assertion to finish this refactor.

## ADR Check

**ADR required: no new ADR.** The
[accepted refactor roadmap](2026-07-03-web-scraping-refactor-design.md)
already assigns provider code and search workflow to these packages.
[ADR-090](../../ADR/090-configured-searx-egress-policy.md) governs configured
Searx access and [ADR-105](../../ADR/105-web-scraping-crawl-and-process-local-job-ownership.md)
continues to govern crawl and process-local jobs. No new trust boundary,
public interface, or durable job decision is made here.
