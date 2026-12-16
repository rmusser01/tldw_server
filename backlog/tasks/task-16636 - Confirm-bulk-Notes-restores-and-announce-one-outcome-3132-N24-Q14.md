---
id: TASK-16636
title: Confirm bulk Notes restores and announce one outcome (#3132 N24 Q14)
status: Done
labels:
- frontend
- notes
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Prevent false success after an uncertain restore and give Trash and Undo users a single recovery message.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Only a matching active note can reconcile a failed restore, and unconfirmed notes remain available for retry.
- [x] #2 Partial or unconfirmed restores announce counts and recovery once across Trash and Undo while full success stays concise.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the existing Notes detail contract, shared request recovery, announcing toast and inline Undo. Seven initial regression cases failed, followed by stale Undo after Retry and incomplete counts on cancellation. bunx vitest run --maxWorkers=2 NotesManagerPage.nl05.bulk NotesManagerPage.stage8.trash-restore NotesManagerPage.stage16.bulk-actions NotesBulkActionsBar useNotesBulkRun InlineUndoBanner server-error-message.test useAntdMessage passed 118 tests in 7 files. Playwright Chrome exercised the real bulk bar, live announcer, Ant messages and English translations with simulated partial restore and keyboard Retry at 320, 390 and 1280px. One polite result per action. No manual screen reader listening. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint, 11 copy tests, two English translation parity checks and git diff --check passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Confirm ambiguous restore results only from matching active notes. Combine partial outcome and recovery in one announcement, keep unresolved notes available for Retry, dismiss a resolved Undo offer and report how many notes were restored before cancellation.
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
