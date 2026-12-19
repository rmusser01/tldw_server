---
id: TASK-16647
title: Keep composition input in Chat and Notes workspace searches (#3132 S6 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Do not let choosing an IME candidate filter the list early, move focus to results, erase a query or close the mobile Notes list. Keep the committed search under each existing list owner.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Chat and Notes search boxes display composing text locally and update the list on commit, preserving existing debounce and clear behavior.
- [x] #2 Protect Notes and Trash search Escape, Enter and arrow handling while composing, including unmarked keys and mobile dismissal. Verify ordinary keys still work.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The existing search owners and debounce intervals remain unchanged. Five failing cases covered common Chat history, options history, side panel, Notes mobile dialog and Trash. bunx vitest run --maxWorkers=2 NotesTrashSearch NotesManagerPage.ax03.keyboard-flow NotesManagerPage.ax05.offcanvas-list NotesManagerPage.nl15.trash-polish NotesSidebar.nl04.search-above-views Sidebar.server-only-history Sidebar.tab-conversation-actions Sidebar.recent-chats Sidebar.ownership chat-notes-color-classes.guard passed 161 tests in ten files. bunx vitest run ChatSidebar.coordinator passed 16 more. Initial Webpack startup exceeded 120 seconds. Default dev server with Playwright networking settings compiled /notes in 64 seconds. TLDW_WEB_URL=http://localhost:18648 TLDW_WEB_AUTOSTART=false ./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 --retries=0 --grep 'mobile Notes searches' passed. Chromium IME held とう past the 350ms debounce with no requests, committed 東京 once and verified the two Escape actions and focus return. Shared UI lint passed 7014 files, strict TypeScript and the 26-file strict ratchet passed. Scoped TS passed using Vitest's real react-router-dom types because the WebUI shim lacks MemoryRouter.initialEntries. No Python changes for Bandit. No physical IME or screen reader testing.
PR #5893 integration with dev 5c79c5e4dd moved the existing search hook before the controls ref. The three-way merge now preserves the separate month navigation refs in #5896 without importing that feature. All 44 sidebar, composition, keyboard, Trash search and mobile list tests passed. Scoped ESLint and 24 Chat and Notes copy tests passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep search candidates local in five Chat and Notes search fields. Only committed searches update results. Candidate keys no longer dismiss Notes or clear its query, and Tab stays available for focus navigation.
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
