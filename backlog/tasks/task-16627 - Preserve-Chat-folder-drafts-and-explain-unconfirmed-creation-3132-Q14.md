---
id: TASK-16627
title: Preserve Chat folder drafts and explain unconfirmed creation (#3132 Q14)
status: Done
labels:
- frontend
- chat
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
FolderToolbar clears the name on null and both folder controls can expose raw request errors. Use the existing Chat folder error formatter.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both controls retain the entered name on null and rejection and show actionable recovery without raw details.
- [x] #2 Verify successful creation still closes the input and the picker selects the created folder.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the existing folder creation formatter and dialog. Initial failures exposed raw details, missing null handling and a compact toolbar that never rendered its dialog. Chromium with English labels exposed the date namespace used as a label. bunx vitest run --maxWorkers=2 FolderToolbar FolderPicker FolderChatList folder.owned-operation server-error-message passed 113 tests in 6 files. Local Chromium Playwright fixture with Ant Design, English common translations and a mocked store verified compact and expanded toolbar and picker through null, scope change, name retention and successful retry with selection. Shared UI lint passed after pruning two stale no-explicit-any entries. Strict and scoped TypeScript, strict ratchet, copy lint and its 11 tests, and git diff --check passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Show a shared folder creation dialog in both toolbar layouts. Preserve unconfirmed folder names, explain how to recover, label inputs, and use Date view and specific folder success copy.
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
