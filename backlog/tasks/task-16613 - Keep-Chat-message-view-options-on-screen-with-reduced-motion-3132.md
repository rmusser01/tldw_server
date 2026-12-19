---
id: TASK-16613
title: Keep Chat message view options on screen with reduced motion (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The message view menu stays at the hidden popup coordinates with reduced motion in Chrome. Keep it visible for pointer and keyboard selection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reduced motion opens the options in view and allows selecting Roleplay.
- [x] #2 Standard motion and stored view values remain intact on both client styles.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Shared reduced-motion CSS corrects placement of Ant Select popups without changing the component API. Chrome failed the viewport check before the fix. Isolated transition timing by comparing transition:none against animation:none. node /private/tmp/work613/browser.cjs passed 16 checks for two motion settings and both client styles at 320, 390, 768 and 1440px including pointer and keyboard selection. ./node_modules/.bin/playwright test e2e/smoke/chat-message-views.spec.ts --project=chromium --grep 'message view options stay' passed 1 test using the local webpack server. bunx vitest run --maxWorkers=2 MessageViewSelect Playground.cockpit-controls ChatSettings.message-view chat-notes-color-classes.guard.test.ts passed 55 tests across 3 files. Copy lint and 10 tests, shared UI lint, strict TS, strict ratchet, scoped TS and diff checks passed. No Python changes. No manual screen reader trial.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep dropdowns in view when reduced motion is enabled. Cover keyboard opening and pointer selection on a phone viewport.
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
