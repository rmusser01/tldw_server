---
id: TASK-16018
title: 'GitHub #3132: Navigate the side-panel Chat transcript with the keyboard'
status: In Progress
labels:
- github
- accessibility
- chat
- frontend
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/3994
- https://github.com/rmusser01/tldw_server/pull/4332
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete the extension side-panel portion of N23 in https://github.com/rmusser01/tldw_server/issues/3132. Match the full-page Chat transcript shortcut described in PR #3994 and keep keyboard reading usable through the side-panel virtual window.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Alt+Up and Alt+Down move focus through side-panel Chat messages when the reader is focused on the transcript or a message. Message editors and actions keep their keyboard behavior.
- [x] #2 The next virtualized row mounts and receives focus if it still belongs to the original chat and the reader is still using the transcript. Moving elsewhere or switching chats retires a pending focus request.
- [x] #3 Keyboard navigation pauses the existing follow-latest behavior. The transcript exposes the shortcuts and remains a single live log.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Docs/ADR/049-chat-history-selection-ownership.md governs existing owner-bound selection. This change navigates the displayed rows using the existing virtualizer, scroll behavior and chat source fence. Plan: IMPLEMENTATION_PLAN_issue_3132_sidepanel_transcript_keyboard.md.
Based on origin/dev 9eb144821c. The shortcut only handles the focused log or a message. It uses the current viewport virtualizer, pauses follow-latest through useSmartScroll, and checks both ownership and focus before applying a delayed request. Four regression cases failed before implementation. All 390 tests passed in 16 related suites. A 360px Chromium fixture used the production SidePanelBody and SmartScroll with the real TanStack virtualizer to reach the first and last messages from outside the visible window, navigate adjacent messages, and verify that the composer retains its focus. Shared UI lint and import-cycle checks passed. Scoped ESLint reports only baseline warnings, and TypeScript matched the 12 existing diagnostics. No Python files changed.
Draft PR #4332. Trial merges passed against the current reading model, shared menu, live announcer, request recovery, and side-panel History copy branches.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
