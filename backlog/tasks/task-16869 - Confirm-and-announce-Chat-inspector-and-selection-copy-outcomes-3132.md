---
id: TASK-16869
title: Confirm and announce Chat inspector and selection copy outcomes (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Missing clipboard APIs can produce false confirmation and denied writes fail silently.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Only confirm clipboard success after a write for turns, request payloads and side chat replies.
- [x] #2 Announce failures with actionable guidance without exposing exception details or copied content.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the clipboard utility and shared live announcer. bunx vitest run --maxWorkers=2 horizon1e-selection-sidechat useAntdMessage.test LiveAnnouncer write-clipboard-text history-review-presentation HistorySelectionReview PlaygroundConversationInspector plain-text-preview reasoning-final-answer NotesListPanel.nl04.rows NotesSidebar.collection-view NotesDockPanel.stage1.accessibility ServerChatRow.match-snippet chat-notes-color-classes.guard.test.ts passed 327 tests after two red regressions. Playwright Chrome at 320/375/768/1024/1920 with controlled clipboard and seeded data verified keyboard copy, error and success regions, checkmarks and no horizontal overflow. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No Python or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Only confirm completed copies and announce actionable failures in the inspector and selection chat.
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
