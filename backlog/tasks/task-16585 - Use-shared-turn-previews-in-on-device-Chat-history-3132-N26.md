---
id: TASK-16585
title: Use shared turn previews in on-device Chat history (#3132 N26)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replace the local punctuation stripper with the shared role-aware Markdown excerpt so history preserves identifiers and omits assistant reasoning.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Render readable Markdown excerpts with a 90-character limit, preserving literal identifiers and code while excluding assistant reasoning.
- [x] #2 Keep user input, original metadata, profile isolation, pagination and retry behavior intact. Verify both client styles.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the shared turn preview helper in the metadata query selector, preserving stored messages and the default limit elsewhere. Four regression cases failed before the change. bunx vitest run --maxWorkers=2 plain-text-preview chat.history-metadata history-review-presentation PlaygroundConversationInspector PlaygroundCompareCluster LocalChatList StoredChatTranscript ChatSidebar QuickChatTranscript PlaygroundSelectionSideChat Playground.horizon1e-selection-sidechat WorkspaceChatPanel MarkdownPreview Markdown.surfaces Markdown.heading Message.heading-offset ChatReplyAnnouncer body.message-memo chat-notes-color-classes.guard.test.ts passed 571 tests in 33 files. Playwright Chrome node /private/tmp/work585/browser.cjs passed 10 cases with simulated history metadata and WebUI and extension styles at 320, 375, 768, 1024 and 1920px. Checked role handling, markup, emoji, width and keyboard order. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint and six tests, and diff checks passed. No Python files for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
On-device history now shows plain Markdown excerpts with intact identifiers, hides assistant reasoning and clips after 90 Unicode code points.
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
