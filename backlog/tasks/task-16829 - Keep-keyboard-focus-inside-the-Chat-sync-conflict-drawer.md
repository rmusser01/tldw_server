---
id: TASK-16829
title: Keep keyboard focus inside the Chat sync conflict drawer
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply shared dialog Tab wrapping and the Chat control scale to the sync conflict dialog under #3132 N24 and N25. Restore focus on dismissal and handle disabled or removed resolution buttons.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Opening, tabbing both ways, dismissal and busy actions keep focus predictable and restore the invoking control or main content.
- [x] #2 Chat conflict controls use shared sizes and wrap at narrow widths without hiding the competing versions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the existing Chat toolbar scale and shared dialog Tab wrapper. bunx vitest run --maxWorkers=2 src/services/sync-v2/__tests__ dialog-tab-wrap chat-notes-color-classes.guard passed 11 tests. Shared hooks, strict TS, strict ratchet, scoped tsc, diff and copy lint plus five tests passed. Bandit found no Python in touched UI paths. Playwright at 320 and 1024px verified 44 and 32px controls, long previews, keyboard wrapping, busy state, native Escape, focus return and scope changes with stubbed sync data. No skips.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use a native modal and keep focus on Close while resolution removes controls. Restore focus after dismissal and allow conflict labels to wrap.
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
