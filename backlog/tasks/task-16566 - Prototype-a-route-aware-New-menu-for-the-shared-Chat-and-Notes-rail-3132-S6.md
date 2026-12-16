---
id: TASK-16566
title: Prototype a route-aware New menu for the shared Chat and Notes rail (#3132
  S6)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The shared app menu keeps history on Chat, but lacks the S6 contextual creation menu. Prototype it behind an independent default-off flag using existing guarded Chat and Notes actions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 On Notes and main Chat only, show the current destination first in a shared accessible creation menu in expanded and collapsed rails. Keep the default UI and history isolation.
- [x] #2 Cover keyboard behavior, fresh note requests, Chat cancellation, drawer closure and trial defaults. Verify in Chrome and update the participant trial instructions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses existing routes, sidebar and menu under ADR-151. bunx vitest run --maxWorkers=2 ChatSidebar.coordinator useFeatureFlags.rollout MenuButton.test useClearChat useNotesRouteAddress NotesManagerPage.stage28 Playground.conversation-reset.integration Layout.shell-overrides header-action-policy chat-notes-color-classes.guard.test.ts passed 165 tests after red regressions. Playwright Chrome passed 20 component cases with fixture callbacks at 320, 375, 768, 1024 and 1920 px including both routes and rail states, arrow navigation, Escape, Enter and overflow. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 6 tests, diff checks passed. Bandit is inapplicable as no Python changed. No live server or participant sessions.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added an opt-in New menu that prioritizes the current page, uses existing creation actions and keeps the drawer open on cancelled Chat resets. Documented participant checks before rollout.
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
