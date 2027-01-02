---
id: TASK-16637
title: Give bulk Notes moves and tag updates one actionable warning (#3132 N24 Q14)
status: Done
labels:
- frontend
- notes
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the name Move to Trash throughout progress and recovery. Preserve actionable errors and avoid duplicate announcements from the failure list.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Move to Trash and Add tags distinguish uncertain results, rate limits and scope changes using shared recovery copy.
- [x] #2 The retry list remains accessible without repeating the warning, and Retry and Undo keep their existing targets.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses request recovery classification, the shared announcing message hook and the current Notes bulk retry list. Seven tests failed before implementation. bunx vitest run --maxWorkers=2 NotesManagerPage.nl05.bulk NotesManagerPage.stage8.trash-restore NotesManagerPage.stage16.bulk-actions NotesBulkActionsBar useNotesBulkRun InlineUndoBanner server-error-message.test useAntdMessage NotesManagerPage.stage16.bulk-add-tags NotesManagerPage.stage46.list-reliability NotesManagerPage.stage32.delete-undo chat-notes-color-classes.guard passed 183 tests across 11 files. Chrome Playwright using the real NotesBulkActionsBar, LiveAnnouncer, English resources and shared warning formatter with simulated rate limits verified one polite warning and Enter-key Retry for moves and tags at 320, 390 and 1280px. No manual screen reader listening. All ten changed strings matched between English catalogs. Shared UI lint, strict TypeScript, scoped TypeScript, strict ratchet, copy lint and 11 copy checks passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Name Move to Trash consistently. Give bulk moves, tag changes and restores a shared recovery hint that prioritizes scope changes and avoids misleading retry advice on mixed errors. Keep affected notes and Retry accessible without duplicating the warning.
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
