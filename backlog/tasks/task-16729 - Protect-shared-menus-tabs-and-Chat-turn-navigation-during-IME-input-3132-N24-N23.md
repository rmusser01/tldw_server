---
id: TASK-16729
title: Protect shared menus, tabs and Chat turn navigation during IME input (#3132
  N24 N23)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use existing composition detection so candidate keys do not accidentally invoke commands or move focus.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Shared menu triggers and rows ignore composition without cancelling browser defaults.
- [x] #2 Shared tab and transcript navigation leave composition keys alone.
- [x] #3 Verify normal navigation and activation with regression tests and browser checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses existing composition detection and keyboard behavior without changing dependencies or persistence.
Reproduced seven incorrect keyboard actions before the fix. Quick Chat setup hit the 10s timeout under load. Final run in apps/packages/ui passed 185/185 with ./node_modules/.bin/vitest run --maxWorkers=1 --hookTimeout=120000 --testTimeout=60000 Sidebar.tab-conversation-actions.test.tsx ComposerToolbar.test.tsx src/components/a11y/__tests__/MenuButton.test.tsx NotesGraphInspector.suggestions.test.tsx MessageActionsBar.menu-keyboard.test.tsx QuickChatTranscript.test.tsx VirtualChatTimeline.window.test.tsx body.message-memo.test.tsx. Playwright Chrome isolated fixture passed synthetic IME events with default actions intact and ordinary keyboard activation, tab movement and transcript navigation afterward. Native input method and screen reader listening were not exercised. Shared UI lint, strict TypeScript project and ratchet, scoped UI tsc and git diff --check passed. No Python changes for Bandit or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use shared composition detection for menus, tabs and tools. Capture composition before Ant can invoke a row and share the Alt+Arrow test across transcript layouts.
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
