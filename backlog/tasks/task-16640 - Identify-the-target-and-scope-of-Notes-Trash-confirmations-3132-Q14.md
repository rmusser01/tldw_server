---
id: TASK-16640
title: Identify the target and scope of Notes Trash confirmations (#3132 Q14)
status: Done
labels:
- frontend
- notes
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Name the selected note before permanent deletion and explain that Empty Trash includes notes hidden by search. Preserve synced-copy and irreversible action warnings.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Single-note confirmation uses the selected row title with a safe unnamed fallback.
- [x] #2 Empty Trash handles one, many and filtered notes accurately. Cancel sends no mutation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the shared confirmation dialog and existing Notes lifecycle defined by ADR-142. Three regressions reproduced missing target, singular count and filtered scope. bunx vitest run --maxWorkers=2 NotesManagerPage.nl15.trash-polish NotesManagerPage.nl05.bulk NotesManagerPage.stage8.trash-restore NotesManagerPage.stage32.delete-undo NotesManagerPage.stage33.link-aware-delete-warning NotesTrashSearch NotesManagerPage.stage16.bulk-add-tags NotesManagerPage.ax03.keyboard-flow NotesManagerPage.ax05.offcanvas-list NotesManagerPage.stage21.accessibility-modal-focus chat-notes-color-classes.guard passed 146 tests in 11 files. Chrome Playwright exercised the real confirmation hook and translated copy in isolation at 320, 390 and 1280 px. All 12 dialogs verified the target or scope, synced copies and irreversibility, overflow, Cancel focus and keyboard cancellation. No live mutations. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint and 11 tests, English catalog parity for 11 entries and git diff --check passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Name the note before permanent deletion. For Empty Trash, report one or many notes across all pages, or explicitly include hidden notes during search.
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
