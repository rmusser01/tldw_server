---
id: TASK-16857
title: Give Notes copy actions accessible clipboard recovery (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replace generic copy failures with localized, mode-specific instructions via the shared announcing message API, keeping clipboard payloads intact.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Confirm completed writes and explain how to recover for denied or unavailable clipboard access in content and Markdown modes.
- [x] #2 Ignore stale feedback after another copy, note change or unmount. Verify shared live announcements and existing export behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the shared clipboard utility and announcing message wrapper. All six new tests reproduced missing or stale feedback before the change. bunx vitest run --maxWorkers=2 useNotesExport NotesManagerPage.stage31 NotesManagerPage.stage37 NotesManagerPage.stage45 NotesEditorHeader export-utils.test.ts useAntdMessage.test.tsx LiveAnnouncer chat-notes-color-classes.guard.test.ts passed 68 tests. Chrome Playwright used the Notes header menu, export hook, announcing messages and controlled clipboard at 320/375/768/1024/1920. Verified keyboard use, payloads, pending versus confirmed success, both denied recovery announcements and page width. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint with 5 tests and diff checks passed. No Python or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Notes confirms the selected copy format and offers manual copying or Markdown export on failure. Late results cannot announce after another copy, note change or unmount.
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
