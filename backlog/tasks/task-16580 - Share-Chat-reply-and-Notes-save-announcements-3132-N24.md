---
id: TASK-16580
title: Share Chat reply and Notes save announcements (#3132 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Chat completion and Notes save outcomes use separate live regions inside the app shell, and the changing age of a save can trigger speech without a new save.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Publish reply completions and Notes save outcomes through the shared polite announcer where mounted. Preserve standalone surfaces and suppress duplicate toast feedback.
- [x] #2 Cover repeated replies, quiet streaming, elapsed save time, retry and conflict in tests and verify live-region mutations in Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the app shell announcement context with standalone fallbacks. Red runs failed seven focused checks and one Workspace check. bunx vitest run --maxWorkers=2 ChatReplyAnnouncer NotesSaveStatus NotesManagerPage.stage47 NotesManagerPage.save-state-machine Playground.transcript-log LiveAnnouncer useAntdMessage useLoadLocalConversation MacroRunDetailDrawer MacroStatusCard PlaygroundMessageMacroAddon server-error-message ChatWorkspace InspectorRail WorkspaceStatusStrip chat-macros Message.error-recovery Message.heading-offset PlaygroundUserMessage ChatWorkspaceConsole QuickChatTranscript PlaygroundSelectionSideChat MarkdownPreview Markdown.surfaces Markdown.heading VirtualChatTimeline body.message-memo Message.heading-offset chat-notes-color-classes.guard.test.ts passed 736 tests across 40 files. Chrome Playwright node /private/tmp/work580/browser.cjs observed the real Workspace reply and Notes save components at 320, 375, 768 and 1280 pixels using simulated streams and a controlled clock. No nested completion regions or repeated save announcement after one minute. This verifies DOM updates only, not screen reader audio. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint with six tests and diff checks passed. Bandit inapplicable to frontend files.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat reply completions and Notes save outcomes now use the shared polite announcer in the shell. Standalone surfaces retain feedback. Editing, streaming, toast-owned saves and relative time updates stay quiet. Workspace completion is outside the message log.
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
