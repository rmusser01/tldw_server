# ADR-152: Canonical backend search-engine capability registry and validation boundary

**Status:** Proposed
**Date:** 2026-12-09
**Backfilled from:** not backfilled
**Decision owner:** Project maintainer and design review
**Related task:** TASK-16146
**Related spec/plan:** `Docs/superpowers/specs/2026-12-09-deepseek-search-provider-design.md`, `Docs/superpowers/plans/2026-12-09-deepseek-search-provider.md`

## Decision

Establish `tldw_Server_API/app/core/Utils/search_registry.py` (re-exported via `tldw_Server_API/app/core/Web_Scraping/search/registry.py`) as the single stdlib-only canonical owner of backend web-search engine capabilities, aliases, and per-surface allowlists (REST, MCP, Deep Research, Workflows, and `Utils`), and distinguish caller input validation failures (`WebSearchValidationError`) from server-side credential/provider errors across those surfaces.

## Context

Backend search-engine allowlists were previously duplicated across six modules (`websearch_schemas.py`, `web_search_module.py`, `Research/providers/config.py`, `Workflows/adapters/rag/_config.py`, `Workflows/adapters/rag/search.py`, and `Utils.py`) with intentional per-surface exclusions (for example, `4chan` on REST only, deprecated stubs excluded from MCP). Adding the DeepSeek Search provider (`POST https://api.deepseek.com/v1/tools/search`) also introduced strict caller-visible input limits (128-character Unicode query limit, strict `count` range, IP-only `localization`) that were previously swallowed into generic `"Error performing web search"` / HTTP `502` responses by `search/dispatch.py`.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Keep six separate hardcoded allowlists and append `"deepseek"` to each | Perpetuates multi-file drift whenever search providers are added or retired. |
| Flatten all surfaces into one shared allowlist without capability flags | Breaks intentional surface exclusions (e.g., exposing `4chan` to MCP/Workflows or changing existing Deep Research tests). |
| Surface all `ValueError` messages verbatim from `search/dispatch.py` | Risks leaking server-side credential or configuration details (such as missing API keys) to untrusted callers. |

## Consequences

- Adding or changing a backend search engine requires registering one `SearchEngineSpec` in `Utils/search_registry.py` (re-exported via `Web_Scraping/search/registry.py`, alongside its `search_providers/` adapter and `search/dispatch.py` branch).
- `Utils/search_registry.py` stays stdlib-only inside the foundation `core.Utils` package so `Utils.py` and higher layers can import it without circular dependencies, layering breaches, or startup I/O.
- Callers receive explicit `422` / `invalid_arguments` / `validation_error` responses for `WebSearchValidationError` inputs, while missing server credentials and transport errors stay redacted and non-leaky.
- Search providers continue to enforce ordinary raw outbound egress policy (`ADR-026`, `ADR-090`) unless granted an explicit separate ADR.

The ADR number is local to this unpublished branch and must be checked against `origin/dev` before merge.
