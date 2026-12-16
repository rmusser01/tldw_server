---
id: TASK-16615
title: Announce Chat settings token copies and explain lorebook export failures (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Actor tokens and lorebook exports still call static message methods directly. Use the shared message announcer and map diagnostic export errors to plain recovery copy without server details.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Token copy reports success or failure once and only shows Copied after a successful write.
- [x] #2 Lorebook export failures route through shared request recovery and alert once without exposing raw server details.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses Chat copy feedback, the announcer and request recovery. Four initial tests reproduced premature confirmation, silent messages and unfiltered errors. A fifth reproduced a stale clipboard completion. bunx vitest run --maxWorkers=2 ChatSettingsFeedback PersonaExemplarDebug PersonaChatGuards SceneSettingsRecovery PlaygroundUserMessage PlaygroundConversationInspector PlaygroundSelectionSideChat useAntdMessage LiveAnnouncer server-error-message chat-notes-color-classes.guard.test.ts passed 211 tests in 10 files. node /private/tmp/work615/browser.cjs passed 8 Chrome checks with real live regions and simulated clipboard denial and scope changes at 320,390,768,1440px across both client styles. Copy lint and 10 tests, shared lint, strict TS, strict ratchet for production sources, scoped TS including the new test and diff checks passed. No Python changes. Screen reader listening remains manual.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Only confirm completed token copies. Announce each outcome once and provide safe recovery guidance for failed lorebook exports.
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
