---
id: TASK-18665
title: Fix nightly dev Watchlists PG LIKE parameters, ChaCha test middleware, and
  Env_Vars docs
status: Done
labels:
- ci
- watchlists
- tests
- docs
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix nightly dev test failures across Watchlists_DB PostgreSQL LIKE parameters, 34 PostgreSQL ChaCha test apps missing ChaChaOperationMiddleware, 4 targeted test fixes, Env_Vars.md documentation, and Docs/Published refresh. ADR required: no (bug/test/docs fixes preserving existing contracts).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Bind Watchlists_DB LIKE patterns as SQL parameters and rename token to run_status
- [x] #2 Install ChaChaOperationMiddleware across PostgreSQL ChaCha test apps and repair targeted test fixtures
- [x] #3 Document TLDW_ENV_FILE/MCP_GOVERNANCE_* env vars and refresh Docs/Published against origin/dev
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Neon review fixes: merged origin/dev, refreshed Docs/Published via Helper_Scripts/refresh_docs_published.sh, deduplicated operation_scope import in test_persona_setup_analytics_api.py, created TASK-18665. Verified test_docs_published_refresh.py + test_source_health_filters_postgres.py, guard=0, ruff=0.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed Watchlists_DB PG LIKE parameter binding and B105 rename, installed ChaChaOperationMiddleware across PG ChaCha tests, repaired 4 test fixtures, documented env vars, refreshed Docs/Published on origin/dev, and tracked under TASK-18665. ADR required: no.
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
