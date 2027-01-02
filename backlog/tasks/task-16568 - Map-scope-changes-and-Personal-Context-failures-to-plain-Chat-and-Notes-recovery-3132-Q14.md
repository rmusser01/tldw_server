---
id: TASK-16568
title: Map scope changes and Personal Context failures to plain Chat and Notes recovery
  (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
General request notices miss standalone scope codes. The Personal Context inspector silently drops failed reads and exposes raw exceptions on writes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the shared request copy helper for standalone, wrapped and structured scope changes without altering request handling.
- [x] #2 Show localized recovery for partial reads and unconfirmed updates, preserve successful data and keep proposal edits after failed reviews. Verify the inspector in Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the shared recovery formatter and existing Personal Context controls under ADR-151. Red tests reproduced silent partial failures, lost edits and missed or conflicting scope codes. bunx vitest run --maxWorkers=2 server-error-message.test chat-error-message.test PersonalContextInspectorSection PlaygroundConversationInspector roleplay-resume-send server-chat-load-failure-notice useUndoNotification NotesManagerPage.stage28 NotesAttachments useQueuedRequests form.submit-results InlineUndoBanner chat-notes-color-classes.guard.test.ts passed 253 tests in 13 files. Playwright Chrome exercised the hook and inspector with simulated API failures at 320, 375, 768, 1024 and 1920 px, including keyboard retry and the edited payload. No live backend. Shared hooks passed across 6996 files, strict and scoped TypeScript, strict ratchet, copy lint and 6 tests, and diff checks passed. Bandit inapplicable to frontend changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Shared scope-change copy between Chat and Notes while retaining strict request checks. The inspector now reports partial loads and unconfirmed changes in plain language and keeps edits available after a failed review.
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
