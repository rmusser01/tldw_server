---
id: TASK-45.44.6.13
title: Prune stale TTS Settings design-system baseline entries
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remove only the three stale TTSModeSettings Alert exception rows tracked by https://github.com/rmusser01/tldw_server/issues/1663. Preserve every live guard finding and leave Settings connection and audio installer rows to follow-up after adjacent baseline edits settle.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Remove only the three guard-confirmed stale TTSModeSettings exception IDs.
- [x] #2 Verify live findings and exceptions are identical and no pending baseline conflict is added.
- [x] #3 Record before and after counts and the remaining Settings cleanup.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Removed the three stale TTSModeSettings Alert rows from the shared-product-state baseline; no UI or guard logic changed. On dev 3f285a9087, bun run verify:design-system-state shows Settings 11 blocked / 3 active / 11 stale before and 11 / 3 / 8 after, and repository totals 62 / 21 / 16 before and 62 / 21 / 13 after. The same 62 blocked IDs still cause exit 1; active IDs are identical. All 54 product-state guard tests passed. Checked pending baseline edits against this deletion without adding or changing a conflict. Eight other stale Settings rows remain for follow-up; GitHub #1663 and #1655 own the current counts. Browser QA and Bandit not applicable: baseline data only.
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
