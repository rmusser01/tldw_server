---
id: TASK-16607
title: Make Chat timeline search readable and accessible across widths (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Both Chat entry points load a timeline whose search controls lack accessible names and use fixed widths and jargon. Include this shared surface in the copy and design guards.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Name the search and mode controls, clarify matching modes, and keep controls usable in narrow layouts.
- [x] #2 Guard timeline labels and styling in required lint and verify keyboard, search and layout behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The existing Chat timeline uses the shared type scale and CI rules, with no changes to persistence, API or search semantics. Initial failures covered missed terminology, off-scale inline values, missing control labels, dropped searches while loading and lost focus after clearing. bunx vitest run --maxWorkers=2 TimelineToolbar TimelineModal timeline.search chat-timeline-blocks VirtualChatTimeline PlaygroundCompareCluster chat-notes-color-classes.guard.test.ts drift-rules.test passed 149 tests in 10 files. Copy lint against origin/dev and 8 tests, English catalog parity, strict TS, strict ratchet, scoped UI TS, shared UI lint (7006 files) and diff checks passed. Chrome node /private/tmp/work606/browser.cjs exercised the real modal, store and search with sample nodes and stubbed canvas at 320/375/768/1024/1920px for both client styles. Verified Ctrl+F, keyboard mode selection, 2/1/0 results, Clear with Enter, focus return and toolbar bounds. No live backend or physical screen reader test. No Python changes, Bandit inapplicable.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The Chat timeline has labelled, responsive search controls and a live result count. Searches entered during graph loading run once the messages arrive. The copy and scale checks now include the timeline.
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
