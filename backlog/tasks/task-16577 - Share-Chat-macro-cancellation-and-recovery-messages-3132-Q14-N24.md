---
id: TASK-16577
title: Share Chat macro cancellation and recovery messages (#3132 Q14 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Main Chat silently ignores cancellation failures and reports pending cancellation as complete. Workspace, run details and branch cards can expose raw server text. Share the cancellation lifecycle and localized error recovery across the two surfaces.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Cancellation respects the returned run status, handles rejected and thrown failures, prevents duplicate requests and preserves keyboard access to retry.
- [x] #2 Explain run, load and branch failures without raw error details and verify stale responses, accessible feedback and both Chat surfaces in tests and Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the existing cancellation endpoint, run statuses, shared card and error translator. Eight regression cases failed before implementation. bunx vitest run --maxWorkers=2 MacroRunDetailDrawer MacroStatusCard PlaygroundMessageMacroAddon server-error-message WorkspaceChatPanel chat-macros Message.error-recovery Message.heading-offset PlaygroundUserMessage ChatWorkspaceConsole QuickChatTranscript PlaygroundSelectionSideChat MarkdownPreview Markdown.surfaces Markdown.heading VirtualChatTimeline body.message-memo Message.heading-offset chat-notes-color-classes.guard.test.ts passed 511 tests across 25 files. Playwright Chrome node /private/tmp/work577/browser.cjs passed eight checks at 320, 375, 768 and 1280px for Chat and Workspace with simulated service responses. Verified duplicate suppression, keyboard retry and focus transfer, pending status, detail copy and layout. No live backend or physical screen reader. Compared all 13 English locale entries across web and extension. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 6 tests, and diff checks passed. Bandit inapplicable to frontend changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat and Workspace now share per-run cancellation state, keep retry accessible and distinguish a cancellation request from a confirmed cancellation. The drawer and branch cards show recovery instructions and ignore stale or mismatched results.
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
