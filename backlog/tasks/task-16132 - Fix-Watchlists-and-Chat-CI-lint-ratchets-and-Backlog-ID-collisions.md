---
id: TASK-16132
title: Fix Watchlists and Chat CI lint ratchets and Backlog ID collisions
status: Done
labels:
- watchlists
- chat
- mcp
- lint
- ci
dependencies:
- TASK-16128
- TASK-16129
- TASK-16130
- TASK-16131
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Route direct environment reads in Watchlists source_validation, MCP watchlists_module, and Chat chat_service through core/config_sections, invert upward core.Watchlists.source_preview imports into api.v1.schemas/utils, and renumber offline-allocated Backlog tasks above origin/dev and open PRs (TASK-16128..TASK-16131).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 test_env_read_ratchet.py has zero failures on chat_service.py, watchlists_module.py, and source_validation.py
- [x] #2 test_layering_contract.py has zero failures on core.Watchlists.source_preview
- [x] #3 All Watchlists and Chat Backlog task IDs (TASK-16128..TASK-16132) are unique across local backlog, origin/dev, and open PRs
- [x] #4 All targeted unit tests and Bandit -ll pass with zero regressions
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Routed remaining direct env reads in Watchlists source_validation (WATCHLIST_FORUMS_ENABLED, WATCHLIST_FORUM_DEFAULT_TOP_N), MCP watchlists_module (TLDW_CONTENT_DB_BACKEND), and Chat chat_service (CHAT_MAX_TOOL_CALLS_CAP) through core/config_sections; inverted upward core.Watchlists.source_preview imports out of api.v1.schemas/utils into domain Pydantic models; renumbered offline-allocated Backlog tasks TASK-16073..TASK-16076 to TASK-16128..TASK-16131 above origin/dev and all 196 open PRs (max 16127). Verified: 0 violations on all touched files across test_env_read_ratchet, test_layering_contract, test_service_singleton_ratchet, and test_env_vars_docs_ratchet; 184/184 targeted Watchlists/MCP/Config/Chat tests passed; Bandit -ll 0 issues; backlog-py normalize --check clean.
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
