---
id: TASK-16569
title: Explain saved Chat file failures and wrap original filenames (#3132 Q14 N25)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The saved originals controls echo runtime errors and allow long filenames to exceed the available space. Give actionable localized recovery without exposing exceptions or implying an unconfirmed save failed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared request recovery for preparation, save and download errors. Preserve file limit and verification guidance, selected files and stale request safeguards.
- [x] #2 Apply shared typography, wrap long filenames and verify retry, error alerts, success and narrow layouts in tests and Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The existing Chat file and request recovery contracts remain in place under ADR-151. Red tests exposed raw alerts, lost guidance and a missing selection check after preparation. bunx vitest run --maxWorkers=2 SavedChatFiles saved-chat-files server-error-message.test chat-error-message.test Message.error-recovery Message.source-actions useServerChatLoader.scope chat-history-selection.test chat-notes-color-classes.guard.test.ts passed 463 tests across 10 files. Playwright Chrome at 320, 375, 768, 1024 and 1920 px with simulated server responses verified long labels, keyboard activation, file limits, stable retry ID, save receipt, mismatched file rejection and verified download retry. No live server. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint with 6 tests and diff checks passed. Bandit inapplicable to frontend changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Original Chat files now show localized recovery for validation, uncertain saves and failed downloads. The composer rechecks the active selection after reading files. Long filenames wrap and controls use the shared type scale.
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
