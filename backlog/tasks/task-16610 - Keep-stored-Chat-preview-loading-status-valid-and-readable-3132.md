---
id: TASK-16610
title: Keep stored Chat preview loading status valid and readable (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The stored chat modal nests an Ant Design spinner div inside a paragraph and supplies redundant loading semantics. Keep one valid status region per load.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use valid block structure and expose only the localized loading message in the preview status.
- [x] #2 Verify held, cancelled and successful preview flows and confirm the React nesting warning is gone.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing status semantics and a decorative motion-safe icon without changing history access or state transitions. Two targeted tests reproduced invalid nesting or nested busy indicators before the change. bunx vitest run --maxWorkers=2 server-error-message.test LocalChatList.on-device ServerChatList.history-ux ChatSidebar.coordinator TimelineTranscript StoredChatTranscript QuickChatTranscript TimelineToolbar TimelineModal timeline.search chat-timeline-blocks VirtualChatTimeline PlaygroundCompareCluster chat-notes-color-classes.guard.test.ts drift-rules.test passed 293 tests in 17 files with no validateDOMNesting warning. Copy lint against origin/dev and 8 tests, strict TS, strict ratchet, scoped UI TS, shared UI lint (7008 files) and diff checks passed. Chrome node /private/tmp/work609/browser.cjs passed success and cancellation paths for both client styles at 320/375/768/1024/1920px using the real list and modal with deferred fixture history and a placeholder transcript. No physical screen reader or live-data test. No Python changes, Bandit inapplicable.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
History and stored previews share one localized loading status. Decorative spinners respect reduced motion and leave busy state to the host control.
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
