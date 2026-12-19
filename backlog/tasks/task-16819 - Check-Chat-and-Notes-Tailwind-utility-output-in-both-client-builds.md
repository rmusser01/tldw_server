---
id: TASK-16819
title: Check Chat and Notes Tailwind utility output in both client builds
status: Done
labels:
- frontend
- ci
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Extend the CC-12 regression check to catch missing color utilities across Chat and Notes under both Tailwind configs. Wire the check into frontend CI independently of advisory design drift. Refs #3132 N25.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Detect unknown utilities including variants and opacity while ignoring non-style text and valid utilities.
- [x] #2 Run against actual WebUI and extension CSS output for both Chat and Notes in frontend CI and preserve advisory design drift policy.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. Docs/ADR/335-chat-notes-tailwind-output.md proposes a required frontend CSS compilation check while preserving ADR-098 advisory style review. bunx vitest run --maxWorkers=2 chat-notes-color-classes.guard.test.ts drift-rules.test.ts AssistantSelect.behavior AssistantSelect.tabs BuddyShellPopover.test CharacterReactionSettings.test PlaygroundConversationInspector.test PlaygroundWorkbenchSlot.test passed 188 tests. python Helper_Scripts/ci/run_local_ci.py --fast --base origin/dev passed 117 static tests and 21 workflow tests. Shared hooks, strict TS, ratchet, scoped tsc passed. Bandit unchanged at 71 B101 test findings. Playwright 320px CSS fixtures passed for both builds in light and dark. Dynamic strings and arbitrary values remain outside this named utility check.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Require Chat and Notes named utilities to produce CSS in both clients and repair seven missing styles.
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
