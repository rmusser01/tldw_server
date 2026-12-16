---
id: TASK-16597
title: Make server chat history in the drawer readable and keyboard accessible (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The legacy Chat drawer shows raw states, loses focus when pinning, omits message search matches and tells users to inspect server logs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the shared state badge and plain-text search preview, identify current and untitled chats, and keep keyboard focus and pressed state when sorting pinned rows.
- [x] #2 Name the search field and show actionable localized server error guidance with an available retry. Verify both clients and keep local histories disabled.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the existing server search mode, preview, state badge and recovery contracts. Four red tests first reproduced missing accessible controls, previews and recovery states. bunx vitest run --maxWorkers=2 Sidebar.server-only-history useServerChatHistory ServerChatRow ChatStateBadge plain-text-preview server-error-message.test.ts Layout.delete-all-ownership Layout.shell-overrides chat-notes-color-classes.guard.test.ts passed 254 tests in 12 files. Copy lint and 7 tests, locale parity, strict TS, strict ratchet, scoped UI TS, shared UI lint and diff checks passed. Chrome node /private/tmp/work597/browser.cjs passed 10 cases from 320 to 1920 px with real drawer and simulated queries and storage, checking pin and clear focus, current chat, search previews, retry and offline state. No Python files for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Search server message content in the drawer, show readable matches and chat states, preserve focus when sorting or clearing, and offer retry guidance. Local history stays disabled.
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
