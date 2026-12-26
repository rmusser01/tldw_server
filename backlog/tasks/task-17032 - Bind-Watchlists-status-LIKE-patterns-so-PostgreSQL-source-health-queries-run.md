---
id: TASK-17032
title: Bind Watchlists status LIKE patterns so PostgreSQL source health queries run
status: Done
labels:
- watchlists
- postgresql
- bug
references:
- tldw_Server_API/app/core/DB_Management/Watchlists_DB.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-16951 added parameterised SQL with literal LIKE 'paused%' patterns to Watchlists_DB.py. psycopg reads the literal % as a placeholder, so PostgreSQL source counts, health filters, the overview summary and batched run error counts fail. Bind the patterns as parameters; SQLite behaviour is unchanged.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 count_paused_sources and list_sources with every health filter return correct rows on SQLite and PostgreSQL
- [x] #2 get_overview_summary and the batched source-error run count work on PostgreSQL
- [x] #3 No parameterised SQL reachable on PostgreSQL in Watchlists_DB.py contains an unescaped literal percent
- [x] #4 Focused Watchlists tests show no failures that are not already on dev; Ruff and Bandit show no new findings on the touched files
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no. This binds existing literal patterns as query parameters inside one DAL; no module boundary, API, schema or shared placeholder-conversion rule changes.
Verification: before the fix 6 new PostgreSQL cases and 2 test_configured_store_outages cases failed (SQLite passed); after it all 29 in those two files pass. Focused Watchlists run: 460 passed, 2 failed in test_opml_complete_export.py; both fail identically with dev's Watchlists_DB.py and are repaired by open PR 5960. Ruff and Bandit: no new findings against dev.
Opus review 2026-12-24: no Critical or Important findings, 4 Minor, all fixed: corrected the shared-conversion rationale, reworded AC 4, added watchlist-scoped and forum_disabled cases. After the fixes test_run_source_scope.py (17) and test_configured_store_outages.py (12) pass on SQLite and PostgreSQL. Change summary waived by the owner.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Bound the literal LIKE patterns in _source_selection, _count_source_error_runs_batched and the get_overview_summary paused list. Left the shared placeholder conversion alone: production code also sends native %s SQL through it, so escaping every percent sign there would break those queries. Added SQLite/PostgreSQL regression tests.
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
