---
id: TASK-16608
title: Show accessible Chat timeline states and safe recovery guidance (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Timeline errors expose raw exception text and chat IDs, the loading tip is hidden by standalone Spin, and a root-only graph bypasses the empty state. Reuse Chat recovery classification and give the dialog and states accessible names.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Load and refresh failures use shared localized recovery guidance and never render raw identifiers or codes.
- [x] #2 Name the dialog, announce loading, and show the empty state when the graph contains no messages. Verify both client styles.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing Chat error classification and transient timeline state without changing persistence or APIs. Initial regressions reproduced raw failures, late results after closing, missing empty and loading states and missing dialog name. Replaced the modal mock after Chrome exposed a false positive with aria-label. bunx vitest run --maxWorkers=2 server-error-message.test LocalChatList.on-device ServerChatList.history-ux TimelineToolbar TimelineModal timeline.search chat-timeline-blocks VirtualChatTimeline PlaygroundCompareCluster chat-notes-color-classes.guard.test.ts drift-rules.test passed 273 tests in 13 files. Copy lint against origin/dev and 8 tests, English timeline catalog parity, strict TS, strict ratchet, scoped UI TS, shared UI lint (7006 files) and diff checks passed. Chrome node /private/tmp/work607/browser.cjs and node /private/tmp/work607/search.cjs passed 20 cases using real Ant Design dialog and Alert with fixture graphs, stubbed canvas, both client styles and widths 320/375/768/1024/1920px. Verified accessible name, loading, empty, failure and retry, keyboard search, focus and bounds. No live data or physical screen reader test. No Python changes, Bandit inapplicable.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Timeline loading and refresh share a recovery path. The dialog announces loading, gives localized device history guidance and shows an empty state when only the root exists. Closing invalidates in-flight loads.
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
