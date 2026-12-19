---
id: TASK-16879
title: Share the editable workspace heading in Notes and Chat (#3132 S6)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Prototype discoverable title editing across both headers while retaining the existing Notes input and Chat rename behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A default-off trial provides a consistent title button with visible edit affordance, keyboard focus and accessible description in both headers.
- [x] #2 Notes activation focuses the existing input without changing save state. Disabled and Studio preview headings stay static. Check default behavior and narrow screens.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The optional title control preserves the existing workbench and save paths under ADR-151. Three red tests. bunx vitest run --maxWorkers=2 ChatHeader NotesSaveStatus NotesEditorHeader NotesManagerPage.save-state-machine NotesManagerPage.canonical-save NotesManagerPage.stage1.editor-reliability NotesManagerPage.stage22.accessibility-regression useFeatureFlags.rollout chat-notes-color-classes.guard.test.ts passed 188 tests. bunx vitest run NotesManagerPage.stage44.notes-studio-view passed 11 tests including the preview and edit round trip. Playwright Chrome with both headers, seeded note and chat state and WebUI storage at 320/375/768/1024/1920 verified keyboard and touch, focus return, target height and long titles without overflow. Shared hooks, Studio ESLint, strict and scoped TS, strict ratchet, copy lint and 5 tests, diff checks passed. No Python changes. Trial instructions updated. Live server and participant usability sessions outside fixture coverage.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Share the title button and edit affordance behind ff_workspaceTitle. Keep the original Chat rename behavior and focus the existing Notes input only when editable.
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
