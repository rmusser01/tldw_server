---
id: TASK-16635
title: Explain missing note versions and uncertain restores in Notes (#3132 Q14)
status: Done
labels:
- frontend
- notes
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use translated recovery text for stale and missing versions and explain when a restore result is unknown.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Missing version stops move, restore and permanent deletion with the right refresh guidance.
- [x] #2 Restore conflicts, rejected requests and lost responses get distinct shared recovery copy without server details.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the shared Notes Trash error helper without changing request handling. Four regression cases failed first. bunx vitest run --maxWorkers=2 NotesManagerPage.stage8.trash-restore NotesManagerPage.nl15.trash-polish server-error-message.test NotesManagerPage.nl05.bulk passed 94 tests in 4 files. Playwright Chrome with the real helper, English catalog and Ant messages verified 15 simulated errors at widths 320, 390 and 1280 including rate limits, account changes and unconfirmed writes, checking copy, raw detail exclusion and overflow. Four new English entries matched across both catalogs. Strict and scoped TypeScript, strict ratchet, shared UI lint, copy lint, 11 copy tests and git diff --check passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Explain how to refresh Notes or Trash when a version is missing. Distinguish a stale note, rejected restore and lost response so users can check Trash before repeating an uncertain write.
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
