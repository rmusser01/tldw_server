---
id: TASK-16691
title: Keep encoded Chat errors out of history and Compare previews (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use public error copy in assistant previews, inspector clipboard actions and Compare. Preserve original user text, ordinary Markdown and raw records.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Shared preview handles assistant errors and clipped records without exposing diagnostics or changing user messages.
- [x] #2 Inspector copies the public error text and avoids extracting diagnostics as reasoning. Compare excludes error payloads from answer differences and rendering.
- [x] #3 Verify regression tests, both client styles where applicable and frontend checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the existing stored error format and shared recovery copy without changing persistence. Red tests confirmed encoded errors in previews, comparison, stored transcript and inspector. From apps/packages/ui, bunx vitest run --maxWorkers=2 plain-text-preview chat-error-message.test PlaygroundConversationInspector PlaygroundCompareCluster compare-normalized-preview compare-response-diff PlaygroundChat.diff-preview history-review-presentation Markdown.surfaces Message.error-recovery.integration LocalChatList StoredChatTranscript chat-notes-color-classes.guard passed 410 tests in 13 files. Isolated Playwright Chromium at 320 and 1280 pixels with WebUI and extension styles verified inspector copy, complete and clipped failures, and Alt+Down entry in StoredChatTranscript. The latter used default preference fixtures and a fail-on-render Markdown guard. Shared UI lint passed 7026 files, strict project and scoped TypeScript passed and strict ratchet passed 32 files. Chromium used a simulated clipboard. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Read public error text in assistant history previews and inspector copy, keep diagnostics out of stored Markdown and Compare highlights, and prevent failed answers from being chosen.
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
