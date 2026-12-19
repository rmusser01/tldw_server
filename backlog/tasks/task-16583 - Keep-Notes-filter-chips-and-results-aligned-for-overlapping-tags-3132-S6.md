---
id: TASK-16583
title: Keep Notes filter chips and results aligned for overlapping tags (#3132 S6)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A tag picked under Any can also be required by Inbox or a saved filter. Clearing that pick changes which notes match without changing the combined token list. Reflect the active picks, reload the right rows and invalidate all-matching selections.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the applied tag query for list and matching selection identity. Cover overlapping picks, required tags and omission at the server limit.
- [x] #2 Expose the match mode and overlapping picks in the default-off chip trial and verify focus, visible guidance and removal without editing the saved filter.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The list and matching selection reuse the existing tag request semantics and shared chip trial. Three red regressions reproduced a missing picked tag, stale query and stale selection. bunx vitest run --maxWorkers=2 NotesSidebar ServerChatList useFeatureFlags.rollout useNotesListManagement useNotesMatchingSelection NotesManagerPage.nl12 NotesManagerPage.nl05 useNotesExport notes-list-cache notes-tag-match notes-filter-tokens chat-notes-color-classes.guard.test.ts passed 262 tests across 30 files. Chrome Playwright node /private/tmp/work583/browser.cjs verified the real list hook and sidebar with a simulated backend at 320, 375, 768, 1024 and 1920px under both client styles. Removing the overlapping tag changed request parameters and rows, cleared all-matching selection and retained keyboard focus. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint with six tests, and diff checks passed. No Python files for Bandit. Extended trial notes. Participant feedback remains pending before rollout.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Notes now uses the actual tag search parameters for cached results and all-matching selection. The optional chips explain how tags combine and which picks are also required by the view. Removing a pick leaves the saved filter intact.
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
