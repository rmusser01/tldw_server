---
id: TASK-16609
title: Add a keyboard-readable message view to the Chat timeline (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The timeline graph only handles pointer selection. Offer a text view using the shared transcript reading model, Markdown preview, search results and message actions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Expose every non-root turn including alternative replies, identify speakers and positions, and support keyboard navigation and search in both Chat clients.
- [x] #2 Keep graph controls scoped to the graph and allow keyboard access to message details with focus return. Verify both client layouts.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing transcript, Markdown, timeline actions and per-role type preferences without changing persistence or API contracts. The integration test first failed for the absent Messages toggle. Used the repository Ant Design motion-off test setting for jsdom. bunx vitest run --maxWorkers=2 server-error-message.test LocalChatList.on-device ServerChatList.history-ux TimelineTranscript StoredChatTranscript QuickChatTranscript TimelineToolbar TimelineModal timeline.search chat-timeline-blocks VirtualChatTimeline PlaygroundCompareCluster chat-notes-color-classes.guard.test.ts drift-rules.test passed 278 tests in 16 files. Copy lint against origin/dev and 8 tests, English timeline catalog parity, strict TS, strict ratchet, scoped UI TS, shared UI lint (7008 files) and diff checks passed. Chrome node /private/tmp/work608/browser.cjs passed 10 cases in both client styles at 320/375/768/1024/1920px with sample records and stubbed canvas, storage and media. Verified keyboard navigation, Markdown heading levels, alternative replies, action focus return, search and bounds. No physical screen reader or live-data test. Separate stored preview warning tracked in TASK-16610. No Python changes, Bandit inapplicable.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The timeline now offers an optional chronological Messages view with searchable alternatives, role and model headings, keyboard navigation and the same message actions as the graph.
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
