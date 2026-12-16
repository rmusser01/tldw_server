---
id: TASK-16590
title: Respect independent reading sizes in Quick Chat, Selection Side-Chat and stored
  Chat previews (#3132 N25)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
These transcripts use fixed caption or small prose sizes even when the user chooses larger text. Share the Chat role size mapping and read preferences once per transcript.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the selected user and assistant sizes on plain text, streaming replies and rendered Markdown. Leave controls, errors and non-conversational rows at their existing sizes.
- [x] #2 Verify narrow wrapping, reading navigation, independent sizes, theme overrides and read-only history behavior across both client styles.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses existing Chat preferences and turn rendering. Three regression tests failed on fixed sizes. Strict checking caught undefined values during storage load, now covered by a focus-preserving regression test. bunx vitest run --maxWorkers=2 QuickChatHelper QuickChatTranscript QuickChatMessage option-quick-chat-popout PlaygroundSelectionSideChat Playground.horizon1e-selection-sidechat LocalChatList StoredChatTranscript MarkdownPreview Markdown.surfaces message-size.test.ts chat-notes-color-classes.guard.test.ts passed 196 tests across 18 files. Playwright Chrome node /private/tmp/work590/browser.cjs passed all three transcripts in WebUI and extension styles at 320, 375, 768, 1024 and 1920px with simulated storage, history and streaming service. Checked sizes while loading, 14/20px in both directions and 17px custom medium, wrapping, stream completion and Alt+ArrowDown focus. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint and six tests, and diff checks passed. No Python files for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Quick Chat, Selection Side-Chat and stored transcripts honor user and assistant size choices independently. Shared storage subscriptions run once per transcript and saved sizes apply without replacing focused turns.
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
