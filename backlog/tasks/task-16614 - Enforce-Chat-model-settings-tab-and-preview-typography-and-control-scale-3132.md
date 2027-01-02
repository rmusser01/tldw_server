---
id: TASK-16614
title: Enforce Chat model settings tab and preview typography and control scale (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The required Chat scale guard checks the settings shell but misses its tab contents. Extend both client checks and make nested previews, actor controls and status text readable at narrow widths.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The existing guard covers model setting tabs, actor controls and prompt, lorebook and dictionary previews for both clients.
- [x] #2 Nested content uses the named type and control scale and remains usable with long values on narrow screens.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Existing typography, controls and CI guard cover nested settings. Guard first reported 46 violations. bunx vitest run --maxWorkers=2 chat-notes-color-classes.guard.test.ts ConversationTab CurrentChatModelSettings SceneSettingsRecovery PersonaChatGuards PersonaExemplarDebug PromptAssemblyPreview roleplay-dictionaries-buddy-h4 Playground.cockpit-controls passed 292 tests in 12 files. node /private/tmp/work614/browser.cjs passed 8 Chrome cases at 320,390,768,1440px for both built client styles with synthetic long values, keyboard copy, overflow and minimum size checks. Copy checks and 10 tests, shared lint, strict TS, scoped TS, strict ratchet and diff checks passed. No Python changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Apply the shared scale inside Chat model settings and keep preview and token text readable at narrow widths.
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
