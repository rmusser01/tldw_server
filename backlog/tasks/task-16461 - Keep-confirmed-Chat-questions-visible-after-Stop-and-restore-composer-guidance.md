---
id: TASK-16461
title: Keep confirmed Chat questions visible after Stop and restore composer guidance
status: Done
labels:
- chat
- webui
- regression
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Twelve Chat integration failures reproduced on unchanged dev during #5483 review. Preserve a server-confirmed input on an early user Stop without confirming an unknown reply. Restore the missing note hint and exercise current workbench and search controls.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Retry keeps a single admitted plain or edited question even after whitespace. Missing admission and unknown server outcomes stay guarded.
- [x] #2 An unpicked note is kept in the composer with guidance. Search respects editable controls and the runtime tests use the current inspector.
- [x] #3 Verify the Chat suites on dev and combined with #5483, including the full and compact admission boundaries.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
PR #5483 follow-up. ADR required: no. ADR path: Docs/ADR/049-chat-history-selection-ownership.md and Docs/ADR/151-webui-chat-workbench-consolidation-and-offline-shell.md. Keep the existing ownership, settlement and workbench contracts. Plan: reproduce the failures independently, fix the saved-input and note handling, then verify the mounted UI and the combination with #5483. The human summary gate is waived by the requester only after verification.
Reproduced all 12 cases on unmodified dev before the separate change. The temporary trial passed 36 note, slash, search and inspector checks plus 11 focused Stop checks. Adding a direct assertion that only a confirmed admission can suppress draft restoration.
The saved-question assertion failed in both layouts before the fix. The two pre-admission controls passed. All 415 tests passed on the repair branch. With #5483 at 3c44a64c595, 652 tests across 24 suites passed. After adding the assertion, all 360 history, admission and draft tests passed on the combined tree. These runs overlap. Scoped ESLint and the strict frontend type check passed. The package-wide compiler reports 69 existing dev errors, none in these six files. Bandit cannot parse TypeScript and no Python changed. Reviewed recovery scope, result ownership and cancellation paths manually. No change to API or user documentation.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep an admitted question on an early user Stop without marking its server reply settled. Preserve the draft when admission is missing. Show note guidance before unknown-command confirmation and exercise the current inspector, search and native edit paths in integration tests.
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
