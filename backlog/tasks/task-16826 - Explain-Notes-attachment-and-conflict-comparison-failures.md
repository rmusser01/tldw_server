---
id: TASK-16826
title: Explain Notes attachment and conflict comparison failures
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use shared recovery copy for attachment actions and server comparison under #3132 Q14. Do not display runtime errors or suggest redoing uncertain writes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Attachment reads and writes receive actionable localized guidance without losing Sync, permission and Undo behavior.
- [x] #2 A failed server comparison announces recovery and keeps both version choices disabled.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the shared formatter and existing alert convention. bunx vitest run --maxWorkers=2 NotesUxRemediation.adr142 NotesManagerPage.stage4.revision-attachments NotesDockPanel.task-backed-todos server-error-message.test chat-notes-color-classes.guard passed 127 tests. Copy lint and five tests, shared hooks, strict TS, strict ratchet, scoped tsc and diff checks passed. Bandit found no Python in the UI directories. Playwright mounted the comparison dialog and attachment panel at 320 and 1024px. Errors fit without raw details, comparison choices stayed disabled and the rename draft survived. No skips.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Give Notes attachment actions and comparison failures localized recovery, name the rename field and remove seven obsolete lint suppressions.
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
