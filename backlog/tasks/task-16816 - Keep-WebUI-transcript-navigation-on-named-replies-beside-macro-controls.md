---
id: TASK-16816
title: Keep WebUI transcript navigation on named replies beside macro controls
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Expose keyboard shortcuts on navigable Chat logs and preserve the spoken reply label when the message has sibling controls. Refs #3132 N23.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Alt+Arrow selects a single direct article even with a sibling control and retains group focus for Compare turns.
- [x] #2 Expose keyboard shortcuts only when the transcript contains navigable turns.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse existing transcript navigation and article labels. Four red checks. Vitest run VirtualChatTimeline.window body.message-memo PlaygroundChat.search.integration Playground.transcript-log.integration Message.error-recovery.integration Markdown.heading-outline Message.heading-offset.integration passed 204 tests. Playwright Chrome on a mounted scroll parent with 150 items at 320/390/1280 verified macro reply and Compare focus, reverse and clearing. Separate initial mount issue tracked independently. Strict TS, scoped TS, ratchet, shared lint passed. No Python to scan.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Web Chat exposes Alt+Arrow shortcuts and focuses the named article beside macro controls. Both logs release shortcuts when empty.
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
