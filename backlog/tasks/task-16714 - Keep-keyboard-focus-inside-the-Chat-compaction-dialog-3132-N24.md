---
id: TASK-16714
title: Keep keyboard focus inside the Chat compaction dialog (#3132 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use native modal behavior and shared dialog Tab handling so compaction opens with keyboard focus, isolates background controls and returns to its launcher.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Open with focus inside and wrap Tab in both directions, skipping disabled Apply.
- [x] #2 Escape dismisses only the top dialog and restores the launcher on cancel and apply.
- [x] #3 Exercise the compiled dialog in Chrome with keyboard input at phone and desktop widths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the native Chat dialog and shared Tab handling already used for sync conflict resolution.
Two initial tests failed for missing focus entry and global Escape handling. Chrome reproduced loss of launcher focus on native dialog removal, fixed with a guarded fallback. In apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=1 CompactionPreviewModal.test.tsx PlaygroundConversationInspector dialog-tab-wrap chat-notes-color-classes.guard.test.ts passed 38 tests in 4 files. Playwright in Chrome with compiled component and launcher at 320x480 and 1440x900 verified background inertness, initial focus, Tab wrap, Escape isolation, Cancel, Apply, boundary identity and focus return. Shared lint, strict TS, scoped TS, strict ratchet and diff checks passed. Native screen reader listening remains external. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use native modality and the shared Tab handler for Chat compaction. Restore the keyboard launcher if removal leaves focus on the document body.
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
