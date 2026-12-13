---
id: TASK-45.44.6.11
title: Migrate active Settings alerts to the design system
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Migrate the active Chatbooks availability, empty Splash card selection, and empty STT model notices to the shared Alert under https://github.com/rmusser01/tldw_server/issues/1663. Remove the verified Splash and STT rows and two stale Prompt and connection records. Keep the Chatbooks exception for follow-up after the adjacent Chunking cleanup.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared Alert in Chatbooks, Splash, and STT settings without changing their conditions or copy.
- [x] #2 Cover the alert states and preserved control behavior with focused tests.
- [x] #3 Retire the three active findings and remove only the four verified-stale records that do not add a baseline merge conflict.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated the three Settings alerts with their translated copy and conditions intact. Regression coverage confirms Chatbooks export remains disabled when unavailable, Splash preview tracks enabled cards, and the STT notice waits for the model response. Retired the Splash and STT rows, then removed the stale Prompt and connection-error records. The baseline follow-up leaves identical live finding IDs; bun run verify:design-system-state reports Settings 11 blocked / 0 active / 12 stale before it and 11 / 0 / 10 after it. The guard exits 1 for 62 unchanged blockers. All 60 rerun guard, Chatbooks, and Settings notice tests passed. Pending baseline merge checks found no added conflicts. Chatbooks and the other connection row stay for #1663 to avoid overlap with #4477 and #4536. The follow-up changes baseline data only, so browser QA and Bandit do not apply.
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
