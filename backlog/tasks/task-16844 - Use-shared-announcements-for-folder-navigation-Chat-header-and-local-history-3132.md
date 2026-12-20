---
id: TASK-16844
title: Use shared announcements for folder navigation, Chat header and local history
  (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Announce visible outcomes on both clients. Preserve the stable local loader, account checks and existing export feedback. Guard remaining direct static message usage.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Folder, header, load and erase actions use shared announcements. Obsolete operations stay silent and existing feedback is preserved.
- [x] #2 Cover active and stale errors, warning and successful feedback, and guard against new direct static toasts on these paths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses shared announcement and request recovery APIs in both clients. bunx vitest run --maxWorkers=1 Layout.shell-overrides Layout.delete-all-ownership Header.character-mode Header.share-links Header.tts-clips FolderChatList useLoadLocalConversation Sidebar.transition-admission Sidebar.server-only-history useAntdMessage ChatSidebar.history-navigation passed 214 tests. WebUI bunx vitest run --maxWorkers=1 WebLayout.chat-scroll-contract passed 77. Shared UI lint and WebLayout ESLint, strict TypeScript and ratchet, scoped checks with each client's aliases, copy lint with five tests, English plural checks and diff checks passed. Bandit found no Python on touched paths. Playwright in Chrome at 320 and 1024 verified one permission error, retained folder draft, successful retry and dialog closure.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Route folder and history messages and Chat title warnings through the shared announcer. Keep the local loader stable and ignore stale results. Explain local read and deletion failures and unconfirmed folder updates.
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
