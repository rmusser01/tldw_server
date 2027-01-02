---
id: TASK-16817
title: Mount long Chat transcripts for keyboard reading without a parent refresh
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The first layout pass runs before the scroll parent ref attaches, leaving virtualized transcripts without accessible turns until a later render. Refs #3132 N23.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A thousand-turn transcript renders a bounded window immediately without a forced parent rerender.
- [x] #2 Alt+Arrow can reach an offscreen named reply immediately and survives normal refreshes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Both transcript views use callback refs to mount the existing virtualizer with the scroll parent attached. Reproduced missing initial rows and a null side-panel parent. Installed locked Bun dependencies after a shared checkout resolved virtual-core 3.13.18 instead of pinned 3.13.19. Vitest run VirtualChatTimeline. body.message-memo PlaygroundChat.search.integration Playground.transcript-log.integration Message.error-recovery.integration Markdown.heading-outline Message.heading-offset.integration passed 215 tests. Playwright Chrome on the real 150-row virtualizers with fixture articles and stubbed panel services passed first load and offscreen navigation at 320/390/1280. Strict and scoped TS, strict ratchet, shared lint and diff checks passed. No Python to scan.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Made Chat transcripts readable on first mount in both views, removing a forced parent refresh from the window test.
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
