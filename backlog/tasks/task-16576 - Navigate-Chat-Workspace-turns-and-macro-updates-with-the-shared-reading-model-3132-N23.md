---
id: TASK-16576
title: Navigate Chat Workspace turns and macro updates with the shared reading model
  (#3132 N23)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Chat Workspace passes a heading offset but skips the transcript reading model. Use the shared log and provide navigable, named turns for workspace messages and active macro cards.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Alt+Up and Alt+Down navigate user and assistant messages and active macros. Nested controls and history review keep keyboard ownership.
- [x] #2 Preserve the workspace heading hierarchy, expose model and position and verify streaming focus, Markdown and existing recovery behavior in tests and Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses existing transcript and Markdown components. Three initial regression cases failed because the panel lacked a log and nested headings. bunx vitest run --maxWorkers=2 WorkspaceChatPanel MacroStatusCard Message.error-recovery Message.heading-offset PlaygroundUserMessage ChatWorkspaceConsole QuickChatTranscript PlaygroundSelectionSideChat MarkdownPreview Markdown.surfaces Markdown.heading VirtualChatTimeline body.message-memo Message.heading-offset chat-notes-color-classes.guard.test.ts passed 445 tests across 21 files. Playwright Chrome node /private/tmp/turn576/browser.cjs passed eight cases across 320, 375, 768 and 1280px in bubble and flat layouts with safe and compatibility Markdown. Used real workspace panel, message and macro components with simulated history controls, chat state and services. Checked focus, recorded model via accessibility snapshot, scroll retention during updates and nested controls. Alt arrows on nested buttons retain native browser scroll behavior. No physical screen reader or live backend. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 6 tests, and diff checks passed. Bandit inapplicable to frontend changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat Workspace supports Alt+Up and Alt+Down for user, assistant and macro articles. Level-three turn headings sit below the panel title, with authored headings nested underneath. History review remains in the same scroller outside the log.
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
