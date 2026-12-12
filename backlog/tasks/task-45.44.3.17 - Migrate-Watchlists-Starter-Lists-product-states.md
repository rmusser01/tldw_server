---
id: TASK-45.44.3.17
title: Migrate Watchlists Starter Lists product states
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Migrate Starter Lists catalog and apply notices plus feed and pack status tags to shared Alert and Badge under https://github.com/rmusser01/tldw_server/issues/1660. Preserve retry, translations, selections, subscription counts, and apply behavior. Leave catalog metadata and baseline data unchanged.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Render the three product-state notices and four indicators with the shared Alert and Badge.
- [x] #2 Preserve retry, subscription labels and counts, and apply failure recovery.
- [x] #3 Clear the five Starter Lists findings without changing the baseline.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Moved the three Starter Lists notices and four subscription and feed-access indicators to the shared Alert and Badge. The catalog Retry stays inside the error alert; apply errors preserve the selected feeds and custom name. All 115 focused tests passed, and both changed files pass TypeScript and ESLint. The guard clears only the five Starter Lists findings, with no baseline edits. Jobs/Scheduler/Watchlists has 5 blocked on this branch and is expected to reach zero after both this migration and #4498 land. The repository guard still reports other existing findings. Bandit not applicable: no Python files changed.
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
