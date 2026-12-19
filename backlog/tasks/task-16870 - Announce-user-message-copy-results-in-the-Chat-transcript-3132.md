---
id: TASK-16870
title: Announce user message copy results in the Chat transcript (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The user turn shows a checkmark before the clipboard write resolves and does not handle failures.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared Chat copy feedback for user turns, with success only after resolution.
- [x] #2 Verify missing or denied clipboard access and keyboard feedback without changing the copied text.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The shared Chat copy hook now serves the user bubble too. bunx vitest run --maxWorkers=2 PlaygroundUserMessage Message.loaded-server-chat-knowledge Message.error-recovery Message.routing-fallback Message.memoization horizon1e-selection-sidechat useAntdMessage.test LiveAnnouncer write-clipboard-text history-review-presentation HistorySelectionReview PlaygroundConversationInspector plain-text-preview reasoning-final-answer NotesListPanel.nl04.rows NotesSidebar.collection-view NotesDockPanel.stage1.accessibility ServerChatRow.match-snippet chat-notes-color-classes.guard.test.ts passed 616 tests after the pending-state regression failed as expected. Playwright Chrome at 320/375/768/1024/1920 with a controlled clipboard verified keyboard focus, pending, success, rejection, exact Markdown, live feedback and no overflow. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No Python or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Wait for user message writes to complete before confirming and announce recoverable clipboard errors.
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
