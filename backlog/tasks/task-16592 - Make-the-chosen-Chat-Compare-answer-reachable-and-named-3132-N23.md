---
id: TASK-16592
title: Make the chosen Chat Compare answer reachable and named (#3132 N23)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep the chosen reply navigable even when model filters hide its original card.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Expose the chosen response under a level-two heading with model, position and selected control state. Keep embedded headings nested and scope the choice to the correct comparison.
- [x] #2 Keyboard readers can reach the chosen answer when the original is hidden and encounter no duplicate shortcut stop while it is visible. Verify both clients.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the existing transcript navigation contract and localized labels. bunx vitest run --maxWorkers=2 VirtualChatTimeline PlaygroundCompareCluster Playground.horizon0c-layout-a11y Message.heading-offset Playground.transcript-log.integration PlaygroundChat.compare PlaygroundChat.winner-copy PlaygroundChat.normalized-preview PlaygroundChat.diff-preview PlaygroundChat.model-identity compare-response-diff compare-normalized-preview reasoning-final-answer plain-text-preview Markdown.surfaces message-size.test.ts chat-notes-color-classes.guard.test.ts passed 218 tests in 19 files after the new test initially failed on the missing article. Playwright Chrome node /private/tmp/work592/browser.cjs passed 10 cases with WebUI and extension styles from 320 to 1920 px, real timeline and comparison, simulated data and stubbed message cards. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint and six tests, and diff checks passed. No Python files for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Name the chosen answer by model and position, expose selection state, restrict choices to this comparison and substitute the chosen answer for a hidden card during Alt+Arrow navigation.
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
