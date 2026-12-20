---
id: TASK-16567
title: Keep Chat reply actions and shared menu keyboard focus visible (#3132 N24 N25)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The reply action menu lacks viewport bounds and uses small text. Opening a scrollable menu at its last action can focus an offscreen choice. Preserve accessible disabled reasons and keyboard behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Bound the reply action popup on narrow or short screens, wrap translated labels and use shared control typography.
- [x] #2 Reveal the focused edge inside scrollable menus without moving the transcript or reclaiming focus after the user moves on. Cover with unit and Chrome checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the existing shared menu focus hook and control scale under ADR-151. Three red regressions then bunx vitest run --maxWorkers=2 MenuButton.test MessageActionsBar NotesEditorHeader NotesGraphInspector NotesListPanel.nl04 ChatSidebar.coordinator ConversationMenu PlaygroundAttachmentButton Playground.accessibility-regression chat-notes-color-classes.guard.test.ts passed 176 tests in 16 files. Playwright Chrome rendered the real reply menu with fixture callbacks and long text at 320x568, 375x667, 568x320, 1024x768 and 1920x1080 with three trigger positions each. Verified Arrow Up, Home, End, Escape, no page scroll, no horizontal overflow, visible focus and 13px actions. No live backend. Shared hooks, copy lint with 6 tests, strict TypeScript, strict ratchet, scoped TypeScript and diff checks passed. Bandit inapplicable to frontend changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Bounded the Chat reply menu, wrapped long actions and explanations, and kept opening focus visible in scrolling menus without overriding a subsequent focus change.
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
