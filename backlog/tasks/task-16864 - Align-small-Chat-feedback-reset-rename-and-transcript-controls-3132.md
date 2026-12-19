---
id: TASK-16864
title: Align small Chat feedback, reset, rename and transcript controls (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The control-height audit found 20px source rating buttons and 24px icon actions across Chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the shared 28px compact size, preserve focus rings and avoid narrow layout overflow for the affected controls.
- [x] #2 Verify source ratings, parameter reset, artifact rename, inspector actions and selection actions with focused tests and a browser check.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the established compact and large control sizes. bunx vitest run --maxWorkers=2 SourceFeedback ModelParamField ArtifactsPanel PlaygroundConversationInspector horizon1e-selection-sidechat ModelParamsPanel chat-notes-color-classes.guard.test.ts drift-rules.test.ts passed 138 tests. Playwright Chrome with seeded panels and mocked services verified 28px controls, keyboard activation and inspector wrapping at 320/375/768/1024/1920 and enlarged 20px root text at 320/375/420 with touch enabled. Before the fix the inspector reached 359px in a 320px viewport. Advisory drift scan of 4153 files found nine fewer named control size candidates. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint with 5 tests, diff checks passed. No Python or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Enlarge small Chat actions and wrap inspector view labels to keep all three controls accessible on narrow screens.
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
