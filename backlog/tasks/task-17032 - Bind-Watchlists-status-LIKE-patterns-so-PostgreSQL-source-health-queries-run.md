---
id: TASK-17032
title: Bind Watchlists status LIKE patterns so PostgreSQL source health queries run
status: In Progress
labels:
- watchlists
- postgresql
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-16951 added parameterised SQL with literal LIKE 'paused%' patterns to Watchlists_DB.py. psycopg reads the literal % as a placeholder, so PostgreSQL source counts, health filters, the overview summary and batched run error counts fail. Bind the patterns as parameters; SQLite behaviour is unchanged.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 count_paused_sources and list_sources with every health filter return correct rows on SQLite and PostgreSQL
- [ ] #2 get_overview_summary and the batched source-error run count work on PostgreSQL
- [ ] #3 No parameterised SQL reachable on PostgreSQL in Watchlists_DB.py contains an unescaped literal percent
- [ ] #4 Focused Watchlists tests, Ruff and Bandit pass on the touched files
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no. This binds existing literal patterns as query parameters inside one DAL; no module boundary, API, schema or shared placeholder-conversion rule changes.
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
