---
id: TASK-18573
title: Improve /watchlists UX for feed item deletion, manual checks, briefing updates,
  and auto-scheduled feeds
status: Done
labels:
- watchlists
- ux
- frontend
- backend
references:
- Docs/superpowers/plans/2026-12-28-watchlists-ux-triage-briefings-scheduling.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address user confusion on /watchlists around marking items read, deleting old/read feed items, manually refreshing feeds, updating/editing briefings, and newly added feeds not auto-updating on a schedule. Adds reversible soft-delete/batch-cleanup/restore for scraped_items, dynamic all_watchlist_sources monitor scope + orphaned schedule reconciliation, watchlist-wide check-now support, and cohesive UX across Updates, Feeds, and Briefing tabs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Scraped items support single delete, batch/old-item cleanup (with dry-run preview, exclude_queued default, published_at||created_at age filter, SQLite/Postgres JSON ID binding), and undo restore while keeping seen_items dedupe intact
- [x] #2 Monitors support dynamic all_watchlist_sources scope (default in guided flows) and backend scheduler reconciles orphaned scrape_jobs with wf_schedule_id IS NULL under ADR-322 fencing
- [x] #3 Updates tab unifies Read/Unread terminology, surfaces Check feeds / Mark read / Clean up in an always-visible action bar with inline row actions, reader delete, auto-appearing selection bar, and stacked Undo notifications
- [x] #4 Briefing and Feeds tabs surface Update briefing now, Edit briefing, Check feeds only / Check all feeds, and Not scheduled feed indicators with one-click attach/schedule
- [x] #5 Backend pytest, frontend vitest, mechanical CI gates, and runtime verification pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no (links ADR-141, ADR-116, ADR-322, ADR-069; reuses watchlists deleted_at/restore_expires_at pattern and extends JobScope/SourcesCheckNowRequest additively). Design spec drafted at Docs/superpowers/specs/2026-12-28-watchlists-ux-triage-briefings-scheduling-design.md.
Implementation plan drafted at Docs/superpowers/plans/2026-12-28-watchlists-ux-triage-briefings-scheduling.md (8 TDD tasks covering DB soft-delete, API endpoints + check-now, dynamic scope + scheduler reconciliation, API types/services, Updates tab, Briefing tab, and Feeds/Monitors/Starter Packs).
Verification: Backend pytest 42/42 passed (test_items_delete_restore_db, test_items_delete_and_check_now_api, test_dynamic_scope_and_schedule_reconcile, test_first_class_watchlists_db, test_first_class_watchlists_api, test_starter_lists_api); Bandit 0 new findings; OpenAPI verify:openapi passed (2401 paths); Frontend Vitest test:watchlists:a11y 12/12 files (143/143), test:watchlists:scale 7/7 files, test:watchlists:typecheck passed, watchlists-latest-locale 99/99, targeted suites 217/217; check-shared-hooks.mjs 7008 files 0 failures; tsc --project tsconfig.strict.json & check-strict-ts-ratchet.mjs passed.
Neon code review fixes: merged origin/dev, extracted _POSTGRES_SCHEMA_DDL and _SQLITE_SCHEMA_DDL from WatchlistsDatabase.ensure_schema (cleared function_size_ratchet ceiling and removed stale baseline entry), added persist_only=True to register_watchlist_schedule so worker-thread _reconcile_orphaned_watchlist_schedules never touches APScheduler or global singleton (+ regression asserting _add_job is forbidden), chunked restoreScrapedItems in batches of 5000 in services/watchlists.ts (+ unit test), added checkFeedsTokenRef in-flight/watchlist-switch guard and switched handleMarkOlderThanDaysRead to effectiveSearchQuery in ItemsTab.tsx, reused findActiveSourceUsage for unmonitoredActiveCount in JobFormModal.tsx, refreshed OpenAPI fingerprint (check+paths pass). Verified: 28 Watchlists backend + function_size tests passed (0 PR ratchet hits), TQT clean, Vitest 81/81 passed, check-shared-hooks 7010 files 0 failures, strict TS ratchet passed.
2027-01-01: merged dev (323a4a63313). Watchlists_DB.py keeps this branch's schema constants; dev's TASK-17040 had only moved the deleted_sources and deleted_jobs tables, which those constants include. Databases built by dev and by the merge were compared on SQLite and PostgreSQL. Added test_dynamic_*.py and test_items_*.py to the product-watchlists-a-r CI shard: three test files of this task were in no shard, so CI never ran them.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented /watchlists UX remediation and auto-scheduled feed fixes across backend and WebUI: reversible scraped_items soft-delete/batch-cleanup/restore preserving source_seen_items dedupe; dynamic all_watchlist_sources monitor scope + ADR-322-fenced orphaned schedule reconciliation; watchlist-wide /sources/check-now with ingested count and system-job exclusion; always-visible Updates action bar, cleanup preview modal, inline row quick actions, reader delete, Delete shortcut, stacked Undo, unified Read/Unread copy, Alerts 404 resilience; Briefing Update/Edit/Check-feeds-only actions; Feeds Check all feeds + Not scheduled badges/attach; dynamic ScopeSelector and Starter Pack monitor toggle.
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
