---
id: TASK-17761
title: Stop Watchlists crashing when an article is checked as the list loads
status: In Progress
labels:
- watchlists
- frontend
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Release PR #5884 frontend unit shard 5/8 failed on ddda9ddc408 with "Maximum update depth exceeded" from ItemsTab and with a lost click in the Research Workspace ACP save test. The first is a product crash. The second is a test race.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Checking an article the moment the list appears keeps the page open and the article checked
- [x] #2 Returning from Reports still restores the page and the checked articles
- [x] #3 The ACP retry tests click Save only once the button accepts clicks
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ItemsTab subscribed to reportSelection, which its own effect writes. A check made while a lower-priority load update was still queued was replayed on every synchronous render, giving a new selection array, another store write and another synchronous render, so the queued update never ran. ItemsTab uses the stored selection only for its initial state, so it now reads it once and no longer re-renders on its own write. The new test failed with the CI error before the change. Ant Design ignores clicks while its button is loading, which outlasted the disabled state in 12 of 32 local runs, so both retry tests now wait for loading to end. The CI click was not observed directly.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
ItemsTab reads the stored report selection once instead of subscribing to a value it writes, which ends the update loop. The ACP retry tests wait for the Save button to stop loading before clicking it.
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
