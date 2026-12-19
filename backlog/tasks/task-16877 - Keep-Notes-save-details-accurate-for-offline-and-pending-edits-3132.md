---
id: TASK-16877
title: Keep Notes save details accurate for offline and pending edits (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The shared status control and existing Notes hover details concatenate the configured host with Stored on even for a draft that has not reached the server.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Limit the server storage claim to an acknowledged current version. Offline, conflicting and unsaved changes never imply that they reached the server.
- [x] #2 Verify the same truthful details through both the normal and trial presentation without altering save behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing save machine presentation. bunx vitest run --maxWorkers=2 NotesManagerPage.save-state-machine NotesManagerPage.stage41.offline-drafting-sync notes-save-machine.test NotesSaveStatus NotesEditorHeader NotesManagerPage.canonical-save NotesManagerPage.stage1.editor-reliability NotesManagerPage.stage22.accessibility-regression useFeatureFlags.rollout chat-notes-color-classes.guard.test.ts passed 250 tests after three red regressions. Playwright Chrome on Notes status and extracted formatter with seeded states at 320/375/768/1024/1920 verified both the default tooltip and trial disclosure, including offline and saved text without overflow. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No Python or documentation changes needed. No live server in the browser fixture.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Only include the configured host in revision details when the save indicator confirms the current version. Preserve version and date through edits, conflicts and offline saves.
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
