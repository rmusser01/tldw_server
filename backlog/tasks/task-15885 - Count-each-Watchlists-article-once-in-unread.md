---
id: TASK-15885
title: Count each Watchlists article once in unread
status: Done
labels:
- watchlists
- ux
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Unread is inflated: an article that cannot be read is recorded as a new unread item on every run, an article already seen is recorded again as an unread duplicate, and articles left out by filters count as unread. On the review data 75 articles made 325 unread items.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Outside a run or monitor view, an article is listed and counted once per Watchlist
- [x] #2 Reading an article keeps it read when a later run records it again
- [x] #3 Articles left out by filters are not unread
- [x] #4 A run still lists everything it recorded
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Rows stay as the per-run log; lists, smart counts and Watchlist summaries skip repeats outside a run or monitor scope (ADR not needed: no contract field changes, documented in Watchlists_API.md). New composite index on source and address prefix, since whole addresses can exceed a Postgres index row. 50,000 rows: counts in under a second. Also fixed: the smart-count query could not run on Postgres without a queue run. Ceiling: a failed row whose link later resolves to a different article address is not matched to the full text.
Renumbered from TASK-15727, which dev also assigned.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Unread counts each article once per Watchlist, keeps read state across runs and ignores articles left out by filters.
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
