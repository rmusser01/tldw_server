---
id: TASK-18575
title: 'Consolidate Watchlists backend hardening and bugfix PRs (#4662 #4671 #4680
  #4845 #5399 #5430 #5525 #5969 #6017 #6040)'
status: Done
labels:
- Watchlists
- back-end
references:
- tldw_Server_API/app/core/DB_Management/Watchlists_DB.py
- tldw_Server_API/app/api/v1/endpoints/watchlists.py
- tldw_Server_API/app/core/Watchlists/fetchers.py
- tldw_Server_API/app/core/Watchlists/pipeline.py
- tldw_Server_API/app/core/Watchlists/template_store.py
- tldw_Server_API/app/services/outputs_service.py
- apps/packages/api-types/openapi.fingerprint.json
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Roll up 10 overlapping Watchlists backend PRs (#4662, #4671, #4680, #4845, #5399, #5430, #5525, #5969, #6017, #6040) onto current dev in a single conflict-free branch so they land together without cascading conflicts on watchlists.py, Watchlists_DB.py, pipeline.py, fetchers.py, template_store.py, and outputs_service.py. ADR required: no (rollup of existing PRs; preserves ADR-303 from #4680 without introducing a new architecture decision).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All 10 Watchlists backend PRs merged cleanly onto current dev with all conflicts resolved
- [x] #2 Watchlists, Collections, Workflows, Services, and Web_Scraping targeted tests pass
- [x] #3 OpenAPI fingerprint, ruff/mypy ratchets, Bandit, and backlog format checks pass
- [x] #4 Subsumed PRs documented for clean closure after rollup ships
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Integration fix: restored _render_default_markdown/_render_default_html helpers in endpoints/watchlists.py with optional summaries parameter so #4845 summary rendering and dev's test_watchlist_reports_api.py monkeypatch both pass.
Additional integration fixes: guarded concurrent ALTER TABLE ADD COLUMN in Watchlists_DB.ensure_schema against concurrent duplicate-column races (re-raising if column still absent), routed update_feed_and_job tags through set_source_tags inside the shared transaction so combined-edit rollback hooks stay intact, and removed stray .daily_md lock file.
Final integration polish: updated Watchlists_DB.ensure_schema column upgrades to use PostgreSQL ADD COLUMN IF NOT EXISTS / SQLite transactional re-check so concurrent startup upgrades pass test_scheduler_controls.py; guarded export_sources_opml against direct-call Query(None) default on watchlist_id so test_opml_complete_export.py passes (14 passed, 1 skipped).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Consolidated 10 overlapping Watchlists backend PRs (#4662, #4671, #4680, #4845, #5399, #5430, #5525, #5969, #6017, #6040) onto current dev in a clean linear branch, resolving conflicts in Watchlists_DB.py (preserving #5525 zero-row schema probe + #4845 article summary columns check and upgrade loop), fetchers.py (preserving #4680 fetch_controls.admit before #5399 EnhancedWebScraper try/finally stop), full_suite_shards.yml, and regenerating openapi.fingerprint.json. ADR required: no (rollup of existing PRs; preserves ADR-303 from #4680). Verified: 247 passed / 27 PG-skipped across targeted Watchlists/Collections/Workflows/Services/Web_Scraping/DB_Management tests + 53 passed pipeline/RSS/source/job tests, ruff/mypy diff-ratchets (0 new findings), static_lint_suite (117 passed), test_full_suite_shards + backlog ratchet (52 passed), Bandit (0 findings), export_openapi_schema --check (OK).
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
