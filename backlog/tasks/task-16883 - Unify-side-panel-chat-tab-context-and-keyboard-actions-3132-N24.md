---
id: TASK-16883
title: Unify side-panel chat tab context and keyboard actions (#3132 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Right-click currently mounts an independent Ant dropdown outside the menu button state. Route row context actions through the existing accessible menu and support the keyboard context shortcuts.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Right-click, Shift+F10, ContextMenu and the visible trigger open one linked menu without switching chats, with keyboard focus and dismissal.
- [x] #2 Verify tab targeting, rename, export submenus and existing selection behavior through integration tests and Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the existing shared MenuButton and tab action callbacks. Three red menu cases plus a red dialog label test. bunx vitest run --maxWorkers=2 Sidepanel/Chat/__tests__/Sidebar. ConversationMenuButton.test a11y/__tests__/MenuButton sidepanel-chat.ownership chat-notes-color-classes.guard.test.ts passed 399 tests across 8 files. Playwright Chrome with two seeded tab rows and the real Ant menu and dialog at 320/375/768/1024/1920 verified Shift+F10, ContextMenu, right-click, touch, Pin and Export JSON targeting, focus restoration, row switching and Rename cancellation. Initial Chrome trace found focus on Close until the dialog-open callback was added. Shared hooks, strict TS, ratchet, scoped TS with repository EPUB declarations, copy lint and 5 tests, diff checks passed. No Python or docs changes needed. Browser fixture used local callbacks, no live server.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Open the single Chat actions menu from the row or the visible button. Give the Rename chat dialog a named title input and focus it after opening or loading the title.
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
