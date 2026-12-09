---
id: TASK-16146
title: Add DeepSeek web search provider and canonical backend search engine registry
status: In Progress
labels:
- websearch
- research
- deepseek
- backend
references:
- Docs/superpowers/specs/2026-12-09-deepseek-search-provider-design.md
- Docs/superpowers/plans/2026-12-09-deepseek-search-provider.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Add DeepSeek official Search API (POST https://api.deepseek.com/v1/tools/search) as a backend web search provider across REST, MCP, Deep Research, Workflows, and Utils, unified behind a canonical search engine capability registry in Web_Scraping/search/registry.py.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Canonical backend search engine registry (Web_Scraping/search/registry.py) drives REST, MCP, Deep Research, Workflows, and Utils allowlists while preserving per-surface exclusions and adding deepseek
- [ ] #2 DeepSeek search adapter (search_providers/deepseek.py) resolves dedicated search key with fallback to DEEPSEEK_API_KEY, enforces ADR-026/ADR-090 raw outbound policy, bounds response size, and maps summary/snippet/content/rerank_score cleanly
- [ ] #3 Fail-fast 128-character Unicode query validation and parameter validation surface clear errors at REST (422), MCP (invalid_arguments), Workflows (validation_error), Deep Research, and perform_websearch dispatch
- [ ] #4 Unit, Hypothesis property-based, integration, compatibility inventory, and Bandit touched-scope checks pass with ADR-152 drafted
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Design spec: Docs/superpowers/specs/2026-12-09-deepseek-search-provider-design.md. ADR check: ADR required: yes (proposed Docs/ADR/152-canonical-backend-search-engine-registry.md); introduces canonical cross-surface backend search-engine capability registry and WebSearchValidationError contract while following ADR-026 and ADR-090 unchanged.
Implementation plan written: Docs/superpowers/plans/2026-12-09-deepseek-search-provider.md (7 TDD tasks).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
