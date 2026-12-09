---
id: TASK-16146
title: Add DeepSeek web search provider and canonical backend search engine registry
status: Done
labels:
- websearch
- research
- deepseek
- backend
references:
- Docs/superpowers/specs/2026-12-09-deepseek-search-provider-design.md
- Docs/superpowers/plans/2026-12-09-deepseek-search-provider.md
- Docs/ADR/152-canonical-backend-search-engine-registry.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Add DeepSeek official Search API (POST https://api.deepseek.com/v1/tools/search) as a backend web search provider across REST, MCP, Deep Research, Workflows, and Utils, unified behind a canonical search engine capability registry in Web_Scraping/search/registry.py.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Canonical backend search engine registry (Web_Scraping/search/registry.py) drives REST, MCP, Deep Research, Workflows, and Utils allowlists while preserving per-surface exclusions and adding deepseek
- [x] #2 DeepSeek search adapter (search_providers/deepseek.py) resolves dedicated search key with fallback to DEEPSEEK_API_KEY, enforces ADR-026/ADR-090 raw outbound policy, bounds response size, and maps summary/snippet/content/rerank_score cleanly
- [x] #3 Fail-fast 128-character Unicode query validation and parameter validation surface clear errors at REST (422), MCP (invalid_arguments), Workflows (validation_error), Deep Research, and perform_websearch dispatch
- [x] #4 Unit, Hypothesis property-based, integration, compatibility inventory, and Bandit touched-scope checks pass with ADR-152 drafted
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Design spec: Docs/superpowers/specs/2026-12-09-deepseek-search-provider-design.md. ADR check: ADR required: yes (proposed Docs/ADR/152-canonical-backend-search-engine-registry.md); introduces canonical cross-surface backend search-engine capability registry and WebSearchValidationError contract while following ADR-026 and ADR-090 unchanged.
Implementation plan written: Docs/superpowers/plans/2026-12-09-deepseek-search-provider.md (7 TDD tasks).
Task 7 verification: 236/236 targeted tests passed (pytest across WebSearch, WebScraping inventory, MCP, Research, Workflows, OpenAPI CI contract, and Published onboarding parity); OpenAPI --check passed (paths=2281, schemas=3523, sha256=90655d1ab076b0b512715ed7b79aa84e87821eb527d107854d32f06ebec8509d); Bandit -q -ll across all 16 touched Python files exited 0 with 0 medium/high findings. Known environment note: OpenAPI export/check ran with Python 3.12.13 (.venv-uat-latest-dev-20261023) and PYTHONPATH=packages/tldw_profile_core/src because default .venv is Python 3.11.13 lacking itertools.batched and worktree-local tldw_profile_core.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented DeepSeek Search API provider (search_providers/deepseek.py) and canonical backend search-engine capability registry (search/registry.py) across REST, MCP, Deep Research, Workflows, and Utils, with fail-fast 128-char validation, ADR-152 (+ Published mirror), refreshed import/OpenAPI artifacts, offline unit/property/integration tests, and clean Bandit check.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
