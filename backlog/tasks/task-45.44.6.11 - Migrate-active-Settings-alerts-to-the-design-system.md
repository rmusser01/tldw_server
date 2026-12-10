---
id: TASK-45.44.6.11
title: Migrate active Settings alerts to the design system
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Migrate the active Chatbooks availability, empty Splash card selection, and empty STT model notices to the shared Alert under https://github.com/rmusser01/tldw_server/issues/1663. Remove the verified Splash and STT baseline rows. Keep the Chatbooks row for a follow-up after the adjacent Chunking cleanup.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared Alert in Chatbooks, Splash, and STT settings without changing their conditions or copy.
- [x] #2 Cover the alert states and preserved control behavior with focused tests.
- [x] #3 Verify all three active exceptions are retired and remove only the two nonconflicting baseline rows.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated the three Settings alerts with their translated copy and triggering conditions intact. Regression coverage confirms Chatbooks export remains disabled when unavailable, Splash preview tracks the enabled-card selection, and the STT empty-state notice waits for the model response. All 82 focused tests passed. The five changed TSX files type-check and introduce no ESLint findings. Settings guard counts are 11 blocked / 0 active / 12 stale, down from three active; two rows were removed and Chatbooks is deferred to #1663 after #4477 to avoid a baseline conflict. Bandit not applicable: no Python code changed.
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
