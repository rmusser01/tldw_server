---
id: TASK-16886
title: Set notification priority for Chat and Notes without duplicate speech (#3132
  N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Routine Ant Design success and information notices interrupt reading as alerts. Use native status semantics on the existing notification and on the persistent Notes link offer while retaining urgent warnings and errors.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Shared notification methods and typed open default success and info to status, preserve explicit roles, and leave urgent or untyped notices alone.
- [x] #2 Check the persistent Notes link prompt, timed Undo and Compare notices with regressions and verify native roles with Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing Ant Design notification roles and shared hook. bunx vitest run --maxWorkers=2 useAntdNotification useUndoNotification useAntdMessage antd-notification-compat NotesManagerPage.stage49 useNotesWikilinkRename PlaygroundCompareCluster PlaygroundChat.compare-contract useTemporaryChatToggle Sidepanel/Chat/__tests__/CharacterSelect chat-notes-color-classes.guard.test.ts passed 124 tests after 6 red regressions. Chrome Playwright harness with real Ant Design App and shared hooks at 320, 375, 768, 1024 and 1920 px verified keyboard Undo, Compare info, restore status, warning and error roles without duplicate live announcements. No live server or screen reader. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 5 tests, and diff checks passed. No Python changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The shared notification hook defaults success and information to polite status across consumers, preserving explicit roles, warnings, errors and timed Undo offers. The persistent Notes link update offer is also polite.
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
