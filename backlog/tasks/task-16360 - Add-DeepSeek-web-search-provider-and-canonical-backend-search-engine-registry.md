---
id: TASK-16360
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
- Docs/ADR/311-canonical-backend-search-engine-registry.md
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
- [x] #4 Unit, Hypothesis property-based, integration, compatibility inventory, and Bandit touched-scope checks pass with ADR-311 drafted
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Design spec: Docs/superpowers/specs/2026-12-09-deepseek-search-provider-design.md. ADR check: ADR required: yes (proposed Docs/ADR/311-canonical-backend-search-engine-registry.md); introduces canonical cross-surface backend search-engine capability registry and WebSearchValidationError contract while following ADR-026 and ADR-090 unchanged.
Implementation plan written: Docs/superpowers/plans/2026-12-09-deepseek-search-provider.md (7 TDD tasks).
Task 7 verification: 236/236 targeted tests passed (pytest across WebSearch, WebScraping inventory, MCP, Research, Workflows, OpenAPI CI contract, and Published onboarding parity); OpenAPI --check passed (paths=2281, schemas=3523, sha256=90655d1ab076b0b512715ed7b79aa84e87821eb527d107854d32f06ebec8509d); Bandit -q -ll across all 16 touched Python files exited 0 with 0 medium/high findings. Known environment note: OpenAPI export/check ran with Python 3.12.13 (.venv-uat-latest-dev-20261023) and PYTHONPATH=packages/tldw_profile_core/src because default .venv is Python 3.11.13 lacking itertools.batched and worktree-local tldw_profile_core.
Final review fix wave: moved stdlib-only search registry into tldw_Server_API/app/core/Utils/search_registry.py (with tldw_Server_API/app/core/Web_Scraping/search/registry.py re-exporting it), moved Utils.py import to top-level, updated ADR-311 (+ Published mirror) and Web_Scraping/Utils READMEs, routed DeepSeek search env/config reads through tldw_Server_API/app/core/config_sections/search_engines.py, documented all 5 DeepSeek search env vars in Docs/Operations/Env_Vars.md (+ Published mirror), extracted helpers in Workflows/adapters/rag/search.py (run_web_search_adapter 180 lines), hardened search_web_deepseek to use http_client.fetch with max_response_bytes + allow_redirects=False + HTTP>=300/400 fail-closed + dict JSON validation + _close_response + plain ValueError for server config need_content typos + error-only dict handling in parse_deepseek_results, expanded unit/workflow/compatibility tests, refreshed import inventory, and verified 0 branch regressions across layering/function-size/env-read/env-vars-docs ratchets, ruff, mypy, Bandit, and 281 targeted tests.
PR #4435 moved from TASK-16146 because dev assigned that ID to Windows PTY imports. ADR-311 is proposed. Regenerated the import inventory, OpenAPI fingerprint and seven missing paths. The independent contract export matched. An oversized score caused OverflowError before the fix. The parser now preserves results and treats the score as missing. All 241 targeted tests passed, including 18 provider tests. Differential Ruff and Bandit showed no new diagnostics.
PR #4435 review. Renumbered the proposed search registry decision to ADR-311 because three other open branches use the original number. The ADR assessment still applies. The scope and rationale are unchanged. Verified both index entries, the published mirror and references. The integration with #4629 and #4171 passed 220 tests. No new Bandit or Ruff findings on the 28 Python files.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented DeepSeek Search API provider (search_providers/deepseek.py) with bounded fail-closed HTTP handling and canonical backend search-engine capability registry (core/Utils/search_registry.py, re-exported via Web_Scraping/search/registry.py) across REST, MCP, Deep Research, Workflows, and Utils, with config_sections/search_engines.py env precedence, fail-fast 128-char validation, ADR-311 (+ Published mirror), documented Env_Vars (+ Published mirror), refreshed import/OpenAPI artifacts, offline unit/property/integration tests, and clean lint/ratchet/mypy/Bandit gates.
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
