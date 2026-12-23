---
id: TASK-45.44.2.12
title: Migrate Audiobook Studio status badges
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Migrate the remaining six Audiobook Studio status Tag exceptions under https://github.com/rmusser01/tldw_server/issues/1659. Use shared Badge across tab indicators, chapter states, and project states. Retire the tab and two chapter rows now; defer one chapter and two project rows to avoid adjacent baseline conflicts.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Preserve visible status labels, counts, duration, icons, and controls with the shared Badge.
- [x] #2 Cover the rendered tab, chapter, and project badge states.
- [x] #3 Verify all six status exceptions are inactive and remove only the three baseline rows that do not add a conflict.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated ten Audiobook Studio tab, chapter, and project statuses to the shared Badge, preserving translated labels, counts, chapter duration, icons, and controls. Kept voice and speed tags unchanged. All 82 focused tests originally passed; the five changed TSX files type-check with no new lint findings. The baseline-only follow-up removes two confirmed-stale ChapterItem rows for error and processing without changing live finding IDs. The badge scope is 0 blocked / 0 active / 3 stale, down from five stale before the follow-up. Ingestion is 6 / 11 / 8 on the branch; the full guard still exits 1 for the same 62 existing blockers. All 67 rerun guard and Audiobook tests passed. The baseline dry run agreed in all 24 orders of the four Ingestion PRs that edit the baseline. One chapter and two project rows remain tracked by #1659. Browser QA and Bandit do not apply to the baseline-only follow-up.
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
