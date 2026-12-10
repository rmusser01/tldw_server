---
id: TASK-45.44.2.12
title: Migrate Audiobook Studio status badges
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Migrate the remaining six Audiobook Studio status Tag exceptions under https://github.com/rmusser01/tldw_server/issues/1659. Use shared Badge across tab indicators, chapter states, and project states. Retire the tab row and record the five adjacent baseline rows for cleanup after the pending migrations land.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Preserve visible status labels, counts, duration, icons, and controls with the shared Badge.
- [x] #2 Cover the rendered tab, chapter, and project badge states.
- [x] #3 Verify all six status exceptions are inactive, with only the nonconflicting tab entry removed from the baseline.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated ten Audiobook Studio tab, chapter, and project status displays to the shared Badge while preserving translated labels, counts, chapter duration, icons, and controls. Kept voice and speed metadata tags unchanged. All 82 focused tests passed; the five changed TSX files type-check with no new lint findings. The guard confirms all six active badge exceptions are retired, with one baseline row removed and five stale rows deferred to issue #1659 to avoid conflicts with pending Ingestion migrations. The full guard still reports unrelated findings. Bandit not applicable: no Python code changed.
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
