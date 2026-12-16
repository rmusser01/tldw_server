---
id: TASK-16644
title: Activate shared Chat and Notes menu actions with Space (#3132 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Ant menu items implement Enter only. Share Space activation across ordinary and checkable actions while respecting custom handlers and focus transfers.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Space selects a focused enabled action once, suppresses page scroll, and returns focus unless the action moved it.
- [x] #2 Keep existing checkbox behavior and leave composing, modified, repeated, canceled and nested-control input safe.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the existing Ant MenuButton selection and focus behavior. Three regression cases failed before the change. bunx vitest run --maxWorkers=2 a11y/__tests__/MenuButton.test.tsx PlaygroundSendControl.accessibility form.delivery-options NotesEditorHeader.stage2.touch-layout Sidebar.tab-conversation-actions PlaygroundImageProviderMenu WorkspaceNewMenu chat-notes-color-classes.guard passed 105 tests in seven files including Notes Copy and From Template submenu actions, side-panel chat actions and both delivery controls. Local Playwright with the production React build of MenuButton and menuCheckboxItem in Chrome at 320 and 1280px confirmed Space selected each action once, transferred focus to the rename field or returned it to the trigger, closed the menu and kept scrollY at zero. No manual screen reader test. Shared lint passed on 7013 files. Direct ESLint reported the same single react-hooks/refs finding reproduced on HEAD and recorded in the existing suppression baseline. No suppression changes. Strict TypeScript, strict ratchet, scoped TypeScript and diff checks passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Share Space activation between focused menu actions and checkbox items. Keep submenu openers with Ant navigation and preserve focus transfers, canceled handlers and nested inputs.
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
