---
id: TASK-16596
title: Align Chat search and content commands with the glossary (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The palette and sidebar use different names for chats, and Ingest Current Page opens a chooser rather than saving a page. The copy gate omits command labels.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use consistent Chat wording across history, recovery, the tutorial and both command palettes. Describe the actual import action and preserve search by earlier labels.
- [x] #2 Enforce command label terminology in copy lint and verify localized catalogs and keyboard behavior on both clients.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the existing glossary, command keywords, i18n catalogs and CI copy checker. The new lint case and 25 UI tests initially failed. bunx vitest run --maxWorkers=2 CommandPalette command-palette ChatSidebar LocalChatList ChatDraftRecovery useKeyboardShortcuts playground-tutorial chat-notes-color-classes.guard.test.ts passed 404 tests. WebUI bunx vitest run --maxWorkers=2 Layout.command-palette.integration shared-research-workspace-cdp-uat.test.ts passed 125. Copy lint and 7 tests, strict TS, strict ratchet, scoped UI TS, shared and scoped WebUI lint and diff checks passed. Extra WebUI TS project reported 20 errors in shared-research-workspace-cdp-uat.test.ts. A compiler host reading HEAD and the working tree confirmed all file positions, codes and messages identical. Verified nine English catalog pairs plus both aggregate entries. Chrome node /private/tmp/work596/browser.cjs passed 10 cases from 320 to 1920 px using real sidebar, draft recovery and command palette with simulated providers and callbacks. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use Find chats and Recent chats across history, recovery and guidance. Explain that Add files or links opens Quick Ingest, retain search aliases and lint command labels.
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
