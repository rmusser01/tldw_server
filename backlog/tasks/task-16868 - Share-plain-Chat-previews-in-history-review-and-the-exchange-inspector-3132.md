---
id: TASK-16868
title: Share plain Chat previews in history review and the exchange inspector (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
History review has its own Markdown transformations and the exchange inspector shows raw markup. Use the same preview path as Notes and Chat while preserving literal code.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared multi-line plain previews for history and inspector rows, retaining generic types and inline code.
- [x] #2 Keep copy and detail actions intact and avoid exposing hidden thinking in exchange excerpts.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses shared plain preview and existing assistant reasoning parser. bunx vitest run --maxWorkers=2 history-review-presentation HistorySelectionReview PlaygroundConversationInspector plain-text-preview reasoning-final-answer NotesListPanel.nl04.rows NotesSidebar.collection-view NotesDockPanel.stage1.accessibility ServerChatRow.match-snippet chat-notes-color-classes.guard.test.ts passed 318 tests including hidden and included history. Chrome Playwright with seeded history and mocked clipboard and services checked keyboard review, clean summaries, unmodified copy, expandable Details and no page overflow at 320/375/768/1024/1920. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint with 5 tests and diff checks passed. No Python or documentation changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use shared multi-line Chat previews in the history chooser and exchange inspector. Keep literal code, omit assistant reasoning from excerpts and retain the original source for Copy.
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
