---
id: TASK-16584
title: Navigate stored Chat previews with the shared turn reading model (#3132 N23)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On-device and cached chat history previews currently render unlabelled articles without turn shortcuts, and authored headings can outrank the transcript.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared Alt+Arrow navigation and turn headings in stored previews, preserving role, time, model and position alongside alternatives, comparison markers and images. Nest authored headings below the turn.
- [x] #2 Keep stored history quiet, start at the first message, respect nested controls and retain read-only and focus restoration behavior. Verify the shared live transcripts and browser accessibility tree.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing shared Chat turn components and Markdown heading policy. Two new red checks initially failed on the missing named region. bunx vitest run --maxWorkers=2 LocalChatList StoredChatTranscript ChatSidebar QuickChatTranscript PlaygroundSelectionSideChat Playground.horizon1e-selection-sidechat WorkspaceChatPanel MarkdownPreview Markdown.surfaces Markdown.heading Message.heading-offset ChatReplyAnnouncer body.message-memo chat-notes-color-classes.guard.test.ts passed 470 tests across 28 files. Playwright Chrome node /private/tmp/work584/browser.cjs passed 10 cases using simulated stored messages with WebUI and extension styles at 320, 375, 768, 1024 and 1920px, checking initial scroll, accessibility snapshot, headings, wrapping, navigation, nested link and empty state. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint and six tests, and diff checks passed. No Python files for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Stored Chat previews now expose labeled turns with keyboard navigation and nested Markdown headings. Static history opens at the beginning without announcing the full transcript.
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
