---
id: TASK-16889
title: Navigate every visible Compare reply with Chat transcript shortcuts (#3132
  N23)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Web Chat currently focuses the generic turn group for nested Compare results. Flat messages without action shortcuts can also be skipped. Reach the named question and each visible model response in both directions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Alt+Down and Alt+Up visit the question and each visible reply in display order through Compare and adjacent turns, including virtualized destinations. Ignore embedded controls and nested logs.
- [x] #2 Flat and bubble transcript articles can receive programmatic focus without adding Tab stops. Verify named articles and keyboard movement in tests and Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends existing transcript navigation within virtualized groups. bunx vitest run --maxWorkers=2 VirtualChatTimeline Message.error-recovery.integration PlaygroundCompareCluster PlaygroundChat.search.integration body.message-memo PlaygroundUserMessage QuickChatTranscript Markdown.heading chat-notes-color-classes.guard.test.ts passed 240 tests after 3 red regressions. Playwright Chrome at 320, 375, 768, 1024 and 1920 px exercised the real virtual timeline and Compare component with fixture message articles. Verified both directions across an offscreen Compare block in a 150-block log. Real message headings and accessible names checked by integration tests. No live server or screen reader. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 5 tests and diff checks passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Alt+Arrow navigation now reaches each rendered question and reply in a Compare turn, skips nested logs and controls, and handles flat transcript messages without shortcuts without adding Tab stops.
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
