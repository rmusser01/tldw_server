---
id: TASK-16600
title: Connect the Notes editor and inspector with shared workspace skip links (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Make the open Outline and Connections panel reachable without traversing long notes and let users return to the editor without closing the inspector or changing the note URL.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Link the editor, inspector toggle and visible panel with valid targets and focus in both directions. Omit links for hidden panels.
- [x] #2 Verify desktop and stacked layouts, focus after closing, and existing Notes and Chat skip behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the shared workspace links and retains the existing ADR-142 inspector layout and disclosure preferences. Two red integration cases first reproduced missing expanded state. bunx vitest run --maxWorkers=2 NotesManagerPage.stage23 NotesManagerPage.ax03 NotesManagerPage.stage19 NotesManagerPage.stage22 NotesManagerPage.stage28 NotesManagerPage.stage40 NotesManagerPage.connections-requests NotesUxRemediation.adr142 NotesEditorHeader NotesInspectorRail PlaygroundWorkbenchSlot chat-notes-color-classes.guard.test.ts passed 159 tests across 13 files, including the full Notes page at 760 and 1440 px in editor and preview modes. Copy lint and 7 tests, locale parity, strict TS, strict ratchet, scoped UI TS, shared UI lint and git diff checks passed. Chrome node /private/tmp/work600/browser.cjs passed 12 cases with the real header and inspector and a fixture editor at 320 to 1920 px with WebUI and extension styles. Checked visible links after scrolling the panel, focus in both directions, unchanged URL and close focus. No Python changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Expose the inspector disclosure state and link the open Notes inspector to the editor. Return directly to the writing field when available or the editor region in Preview. Keep both links out of the closed layout.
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
