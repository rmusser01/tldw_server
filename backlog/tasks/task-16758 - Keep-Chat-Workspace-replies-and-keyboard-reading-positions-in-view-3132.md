---
id: TASK-16758
title: Keep Chat Workspace replies and keyboard reading positions in view (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Connect the shared scroll controls to the actual workspace viewport. Follow replies until a reader navigates away and provide a keyboard path back to the latest turn.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Follow streamed content in the outer transcript viewport
- [x] #2 Preserve reading focus and earlier turns while new text arrives
- [x] #3 Return to the latest messages with a keyboard-accessible control and retained focus
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Use existing smart scrolling and latest-message control on the Chat Workspace viewport.
Vitest run --maxWorkers=2 WorkspaceChatPanel ChatWorkspaceConsole ChatWorkspacePage ChatTranscriptNavigation useSmartScroll ScrollToLatestButton passed 234 tests. Playwright Chromium console fixture with synthetic turns verified following, focus and scroll retention, unseen cue and keyboard return under both client styles at 320 and 1440 px with normal and long titles (8 checks). Shared UI lint, strict frontend TypeScript, strict ratchet, scoped UI TypeScript and diff checks passed. Native speech untested. No Python code or documentation changes, Bandit inapplicable.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Follow replies on the scrollable parent while keeping history review outside the log. Pause for keyboard reading and restore log focus before returning to the latest messages.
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
