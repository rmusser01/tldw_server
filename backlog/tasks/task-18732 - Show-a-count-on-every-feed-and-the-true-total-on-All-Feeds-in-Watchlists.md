---
id: TASK-18732
title: Show a count on every feed and the true total on All Feeds in Watchlists
status: Done
labels:
- watchlists
- frontend
- backend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On /watchlists the All Feeds badge shows the count of whichever feed is selected (the sidebar reads the smart-counts query that is scoped to source_id), and the feed rows show no count. Return per-source counts from /items/smart-counts and use them in the feed list.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every feed row shows its own number of updates
- [x] #2 All Feeds shows the total for the current Watchlist, group, status and search, and does not change when a feed is selected
- [x] #3 Smart Feeds counts still follow the selected feed
- [x] #4 Per-feed counts add up to the total and match the list for that feed
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. One additive response field on an existing endpoint; no new boundary or storage.
Cause: the All Feeds badge read the smart-counts query that is scoped to the selected source_id.
Backend: get_item_smart_counts groups by source and returns by_source beside the totals. Repeats are only dropped within one source, so the parts add up to all.
UI: the feed list reads the same counts without the selected feed. With no feed selected both are one cached query. Badges are left out when an older server omits by_source.
Verification: 118 Watchlists backend tests pass on SQLite; the per-feed check also passes on PostgreSQL 18. 1467 Watchlists UI tests pass; 20 fail the same way without this change (ItemsTab.chat-handoff 2, watchlists-translations-contract 18). Live on /watchlists with 52, 1 and 0 updates: All Feeds stays 53 for each selection; group, search and delete also checked.
Not done: openapi.fingerprint.json is not regenerated, because the local environment does not reproduce the committed value even without this change. paths.d.ts needs no change.
Independent review: requirement met; five findings fixed. Counts now match search text literally like the list (_ and % were wildcards), failed count requests are logged and show no number instead of 0, refresh restarts the feed counts when a feed is selected, badges stay in place while a filter changes, and a long error label can no longer reach the count. Rechecked on SQLite, PostgreSQL 18 and live on /watchlists.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Every feed in the Watchlists feed list shows its own number of updates, and All Feeds shows the total whichever feed is selected.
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
