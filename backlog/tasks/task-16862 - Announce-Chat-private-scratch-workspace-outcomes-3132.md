---
id: TASK-16862
title: Announce Chat private scratch workspace outcomes (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Chat inspector loses a requested name on failure and reports an invented scratch binding while disconnected.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Announce creation and promotion outcomes and preserve names and focus on failure.
- [x] #2 Prevent duplicate submissions, disconnected writes and late binding changes after switching chats.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing scratch endpoints, shared announcements and request recovery. bunx vitest run --maxWorkers=2 Workbench LiveAnnouncer agent-workbench BrowserExecutionHostClient server-error-message.test.ts chat-notes-color-classes.guard.test.ts passed 88 tests. bunx vitest run --maxWorkers=2 useAntdMessage.test useComposerCombobox.test MenuButton.test Markdown.surfaces.test Markdown.heading-offset.test Playground.transcript-log.integration QuickChatTranscript.test app-shell.splash.test form.suggestions-combobox.test drift-rules.test passed 128 tests. Playwright Chrome at 320/375/768/1024/1920 with simulated responses verified keyboard retry, name retention, successful announcements, focus transfers and no page overflow. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No Python or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Announce scratch outcomes, wait for confirmed bindings, keep the name for retry, and move focus only after the destination control is enabled.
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
