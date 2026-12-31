---
id: TASK-18747
title: Bind the Watchlists system monitor name pattern so PostgreSQL queries run
status: Done
labels:
- watchlists
- postgresql
- bug
references:
- https://github.com/rmusser01/tldw_server/pull/6099
- https://github.com/rmusser01/tldw_server/pull/5969
- tldw_Server_API/app/core/DB_Management/Watchlists_DB.py
- tldw_Server_API/tests/Watchlists/test_watchlists_postgres_integration.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR 6099 added the literal NOT LIKE '[System] Manual Source Refresh%' to five queries in Watchlists_DB.py. When such SQL runs with parameters, psycopg reads the bare percent sign as a placeholder and refuses the statement, so on PostgreSQL listing Watchlists, listing monitors, the overview and orphaned schedule recovery fail. SQLite is unaffected. Bind the pattern as a parameter from one shared constant.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Watchlist summaries, the monitor list, orphaned schedule lookup and the overview monitor counts run on PostgreSQL and leave out manual refresh monitors
- [x] #2 All five queries take the pattern from one shared constant as a bound parameter
- [x] #3 PostgreSQL tests reach every one of the five queries
- [x] #4 The whole PostgreSQL Watchlists file passes and the SQLite Watchlists tests show no new failures
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no. This binds an existing literal pattern as a query parameter inside one DAL; no module boundary, API, schema or shared placeholder conversion rule changes.
Cause: psycopg raises "only '%s', '%b', '%t' are allowed as placeholders" for a bare percent sign in SQL sent with parameters. Four queries failed: get_watchlist_summaries, list_jobs, list_orphaned_scheduled_jobs and the monitor query of get_overview_summary. The fifth, list_shared_orphaned_schedule_owners, ran without parameters and worked; it is bound too so all five share one constant and a later parameter cannot break it.
Escaping percent signs centrally in the PostgreSQL backend was rejected: production code also sends native %s SQL through the same conversion (see TASK-17032).
Known dependency: get_overview_summary as a whole still fails on PostgreSQL on this branch, because it also holds literal status LIKE patterns that are already on dev. Open PRs 5969 (TASK-17032) and 6059 both bind those. With 5969 merged in a scratch copy, all five queries run. The new test escapes only those status statements, so it passes before and after they land.
Verification on Python 3.12 and a private PostgreSQL 18: PostgreSQL Watchlists file 10 passed (before: 2 failed, 7 passed, and the new test failed). Other Watchlists tests: 1291 passed, 3 failed, 5 skipped. Other test files that use this store: 770 passed, 3 failed, 21 skipped. The same six fail with the unmodified module: two test_opml_complete_export, test_legacy_for_user_still_initializes_storage, test_legacy_postgres_feed_filter_ignores_malformed_text, and two test_configured_store_outages cases that pass once PR 5969 is merged. Ruff and Bandit: no new findings. Independent Opus review: no Critical or Important findings; its Minor points are wording and are included here.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Moved the manual refresh monitor pattern into _SYSTEM_JOB_NAME_PATTERN and bound it in all five queries, so listing Watchlists, listing monitors and orphaned schedule recovery work on PostgreSQL. SQLite behaviour is unchanged. Added a PostgreSQL test that reaches all five queries. The full overview also needs PR 5969 or 6059.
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
